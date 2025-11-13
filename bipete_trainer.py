import gc
import sys
import logging
from contextlib import contextmanager

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
from torch.optim import AdamW
import torch.nn.functional as F
import torch.nn as nn
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import roc_curve, auc, roc_auc_score, f1_score, precision_recall_curve, average_precision_score


class ScheduledOptim():
    '''A simple wrapper class for learning rate scheduling'''

    def __init__(self, optimizer, n_steps, warmup_steps):
        self._optimizer = optimizer
        self.n_warmup_steps = warmup_steps
        # Enable mixed precision
        self.scaler = torch.amp.GradScaler()
        
        self.lr_scheduler = get_linear_schedule_with_warmup(optimizer=self._optimizer,
                                                            num_warmup_steps=self.n_warmup_steps,
                                                            num_training_steps=n_steps)
    def step_and_update_lr(self):
        "Step with the inner optimizer"
        self.scaler.step(self._optimizer)
        self.lr_scheduler.step()
        self.scaler.update()

    def zero_grad(self):
        "Zero out the gradients by the inner optimizer"
        self._optimizer.zero_grad()

class BiPETETrainer:
    def __init__(self, bipete_classifier, 
                train_dataloader=None, 
                eval_dataloader=None, 
                test_dataloader=None, wandb_run=None, **config):
        """
        bipete_classifier: BiPETE and RNN classifier head
        train_dataloader: train dataset data loader
        eval_dataloader: validation dataset data loader [can be None]
        config: BiPETE & BiPETETrainer param config dictionary
        """
        # Setup cuda device for BiPETE training, argument -c, --cuda should be true
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # model = BiPETE+RNN classifier (state saved every epoch)
        self.model = bipete_classifier
        self.model.to(self.device)
        print(f"BiPETE classifier loaded to {self.device}")

        # Set dataloaders
        self.train_dataloader = train_dataloader if train_dataloader else print("Warning: No train dataloader provided")
        self.eval_dataloader = eval_dataloader if eval_dataloader else print("Warning: No validation dataloader provided")
        self.test_dataloader = test_dataloader if test_dataloader else print("Warning: No test dataloader provided")

        self.optimizer = AdamW(self.model.parameters(),
                              lr=config['lr'], 
                              betas=(config['adam_beta1'], config['adam_beta2']), 
                              weight_decay=config['adam_weight_decay'])
        
        # Initially set scheduler as None
        self.optimizer_schedule = None
        self.criterion = nn.BCEWithLogitsLoss()
        self.save_roc_curve = config['save_epoch_roc_curve']
        self.n_train_samples_seen = 0
        self.curr_epoch = None
        self.config = config
        self.wandb_run = wandb_run
        print("Model Parameters:", f'{sum([p.nelement() for p in self.model.parameters()]):,}')

    
    def save_roc_plot(self, fpr, tpr, auc, output_path, val_or_test='val'):
        plt.figure(figsize=(5,5),dpi=100)
        plt.plot(fpr, tpr, linestyle='-', label='auc = %0.3f'%auc)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.legend(loc='lower right')
        if val_or_test=='val':
            plt.savefig(f'{output_path}_EP{self.curr_epoch}_val_roc_curve.png')
        else:
            plt.savefig(f"{output_path}_test_roc_curve.png")
        plt.close()

    @contextmanager
    def redirect_stdout_to_file(self, file_path):
        original_stdout = sys.stdout
        with open(file_path, 'a') as f:
            sys.stdout = f
            try:
                yield
            finally:
                sys.stdout = original_stdout

    def save_model(self, file_path):
        """
        Saves current model to file_path
        epoch: current epoch
        file_path: model output path which will be file_path+"ep%d" % epoch
        """
        model_path = file_path + f"bipete.model.ep{self.curr_epoch}" 
        torch.save({'epoch':self.curr_epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.optimizer_schedule.lr_scheduler.state_dict(),
                   }, model_path+'.pth')
        print(f"EP:{self.curr_epoch} Model Saved:", model_path)

    def load_model(self, path):
        checkpoint = torch.load(path, weights_only=False, map_location=torch.device(self.device))

        self.model.load_state_dict(checkpoint['model_state_dict'])
        if self.optimizer != None:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.optimizer_schedule != None:
            self.optimizer_schedule.lr_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.curr_epoch = checkpoint['epoch']

    def train_an_epoch(self):
        # Setting the tqdm progress bar
        data_iter = tqdm(enumerate(self.train_dataloader),
                              desc="EP_%s:%d" % ('train', self.curr_epoch),
                              total=len(self.train_dataloader),
                              bar_format="{l_bar}{r_bar}")
        running_loss = 0.0
        running_n_correct = 0
        running_n_samples = 0
        
        # Train an epoch
        for batch_idx, batch in data_iter:
            self.n_train_samples_seen += len(batch)
            
            batch = {key: value.to(self.device) for key, value in batch.items()}
            # keys: ['input_ids', 'attention_mask', 'segment_ids', 'n_days_from_last_visit', 'label']
            input_ids = batch['input_ids']
            segment_ids = batch['segment_ids']
            n_days = batch['n_days']
            lengths = batch['lengths']
            
            self.optimizer_schedule.zero_grad()
            with torch.autocast(device_type="cuda",dtype=torch.float16):
                logit_output = self.model(input_ids,segment_ids,n_days,lengths)
                loss = self.criterion(logit_output, batch['label'].to(dtype=torch.float16).view(-1,1))
            
            self.optimizer_schedule.scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.config['grad_clip_val'])
            self.optimizer_schedule.step_and_update_lr()
            
            # get predictions
            y_pred_prob = F.sigmoid(logit_output)
            y_pred = (y_pred_prob>= 0.5).float().view(-1)
            
            running_loss += loss.item()
            running_n_correct += y_pred.eq(batch['label'].float()).sum().item()
            running_n_samples += len(batch['label'])
            
            # calc metrics & log (log_freq = number of logs made for each epoch)
            if (batch_idx + 1) % (len(data_iter) // self.config['log_freq']) == 0:
                try:
                    auc_sc = roc_auc_score(batch['label'].detach().cpu().numpy(), 
                                        logit_output.detach().cpu().numpy())
                except ValueError:
                    post_fix = {"epoch": self.curr_epoch,
                                "iter": batch_idx,
                                "running_loss": "{:.08f}".format(running_loss / (batch_idx + 1)),
                                "avg_acc": "{:.02f}".format((running_n_correct / running_n_samples) * 100)
                                }
                else:
                    post_fix = {"epoch": self.curr_epoch,
                                "iter": batch_idx,
                                "running_loss": "{:.08f}".format(running_loss / (batch_idx + 1)),
                                "avg_acc": "{:.02f}".format((running_n_correct / running_n_samples) * 100),
                                "auc" : auc_sc
                            }
                
                with self.redirect_stdout_to_file(self.config['output_path']+self.config['log_file']):
                    data_iter.write(str(post_fix))
                
                if self.wandb_run:
                    self.wandb_run.log({'train_loss':running_loss / (batch_idx + 1),
                               'lr':self.optimizer_schedule._optimizer.param_groups[0]['lr'],
                               'train_accuracy': (running_n_correct / running_n_samples) * 100,
                               'train_ROAUC': auc_sc if auc_sc != None else 0
                              },
                              step=self.n_train_samples_seen)

                # reset running metrics
                running_loss=0.0
                running_n_correct=0
                running_n_samples=0

                gc.collect()
                torch.cuda.empty_cache()

    def evaluate(self):
        self.model.eval()

        data_iter = tqdm(enumerate(self.eval_dataloader),
                              desc="EP_%s:%d" % ('validation', self.curr_epoch),
                              total=len(self.eval_dataloader),
                              bar_format="{l_bar}{r_bar}")
        
        validation_loss = 0.0
        total_correct = 0
        total_samples = 0

        lables_ls=[]
        pred_ls=[]
        raw_output_ls=[]

        with torch.inference_mode():
            for step, batch in data_iter:
                batch = {key: value.to(self.device) for key, value in batch.items()}
                # keys: ['input_ids', 'attention_mask', 'segment_ids', 'n_days_from_last_visit', 'label']
                input_ids = batch['input_ids']
                segment_ids = batch['segment_ids']
                n_days = batch['n_days']
                lengths = batch['lengths']
            
                # forward
                logit_output = self.model(input_ids,segment_ids,n_days,lengths)
                loss = self.criterion(logit_output.view(-1), batch['label'].to(dtype=torch.float16))
                
                y_pred_prob = F.sigmoid(logit_output)
                y_pred = (y_pred_prob>= 0.5).float().view(-1)
                
                total_correct+=y_pred.eq(batch['label'].float()).sum().item()
                total_samples+=len(batch['label'])
                validation_loss += loss.item()

                lables_ls.extend(batch['label'].detach().cpu().tolist())
                raw_output_ls.extend(logit_output.detach().cpu().tolist())
                pred_ls.extend(y_pred.detach().cpu().tolist())
            
            f1 = f1_score(lables_ls, pred_ls)
            
            fpr, tpr, _ = roc_curve(lables_ls, raw_output_ls)
            auc_sc = auc(fpr, tpr)
            
            if self.save_roc_curve:
                self.save_roc_plot(fpr, tpr, auc_sc, self.config['output_path'], val_or_test='val')
            
            validation_loss = validation_loss / len(data_iter)
            validation_accuracy = (total_correct / total_samples)*100

            post_fix = {"epoch": self.curr_epoch,
                        "iter": step,
                        "avg_val_loss": "{:.08f}".format(validation_loss),
                        "avg_val_acc": "{:.02f}".format(validation_accuracy),
                        "auc" : auc_sc,
                        "f1_score":f1,
                       }
            
            with self.redirect_stdout_to_file(self.config['output_path']+self.config['log_file']):
                data_iter.write(str(post_fix))
                
            if self.wandb_run:
                self.wandb_run.log({'validation_loss': validation_loss,
                           'validation_accuracy': validation_accuracy,
                           'validation_ROAUC': auc_sc,
                           "validation_f1_score":f1,
                          },
                          step=self.n_train_samples_seen)
        gc.collect()
        torch.cuda.empty_cache()
                
        # set model back to train mode
        self.model.train()

    def train(self, checkpoint_path=None):
        """
        Run train loop config['epochs'] number of times
        if wandb_run is None, metrics will not be logged to wandb
        """
        if not self.train_dataloader:
            raise ValueError("Error: load train dataloader to BiPETETrainer class to run train method")
        
        if self.config['is_scheduler']:
            self.optimizer_schedule = ScheduledOptim(self.optimizer,
                                                     self.config['epochs']*len(self.train_dataloader), 
                                                     self.config['warmup_steps'])        

        if checkpoint_path:
            print("Resume Training from checkpoint:", checkpoint_path)
            self.model.to(self.device)
            # Load model checkpoint
            self.load_model(checkpoint_path, self.model, self.optimizer)
            start_epoch = self.curr_epoch
        else:
            start_epoch=0

        print("Training Start")
        
        # epoch loop
        for epoch in range(start_epoch, self.config['epochs']):
            self.curr_epoch = epoch
            self.train_an_epoch()
            if self.eval_dataloader:
                self.evaluate()
            if epoch%2!=0:
                self.save_model(self.config['output_path'])
        
        if self.wandb_run:
            self.wandb_run.finish()

    def test(self, checkpt_path, verbose=False, log_dir=None):
        if verbose:
            assert log_dir is not None, "verbose param is True. Provide file path to log_dir param"
            logging.basicConfig(filename=log_dir+"test_pred.log", level=logging.INFO)
            logging.info(f"Checkpt: {checkpt_path}")
            
        if not self.test_dataloader:
            raise ValueError("Error: load test dataloader to BiPETETrainer class to run test method")
        
        self.load_model(checkpt_path)
        self.model.to(self.device)
        
        # Set the model to evaluation mode
        self.model.eval()
        
        data_iter = tqdm(enumerate(self.test_dataloader),
                            desc="%s" %('test'),
                            total=len(self.test_dataloader),
                            bar_format="{l_bar}{r_bar}")
        
        total_samples = 0
        lables_ls=[]
        raw_output_ls=[]
        
        with torch.inference_mode():
            for _, batch in data_iter:
                batch = {key: value.to(self.device) for key, value in batch.items()}
                # forward propagation
                input_ids = batch['input_ids']
                segment_ids = batch['segment_ids']
                n_days = batch['n_days']
                lengths = batch['lengths']
            
                # forward
                logit_output = self.model(input_ids,segment_ids,n_days,lengths)
                
                total_samples+=len(batch['label'])
                lables_ls.extend(batch['label'].tolist())
                raw_output_ls.extend(logit_output.view(-1).tolist())
                
                if verbose:
                    for i in range(len(input_ids)):
                        logging.info(f"{batch['person_id'][i].item()}, label: {batch['label'][i]}, pred: {logit_output[i][0]:.4f}")
                
                gc.collect()
                torch.cuda.empty_cache()
            
            n_pos_labels = sum(lables_ls)
            n_neg_labels = total_samples-n_pos_labels
            
            # return AUROC/PRAUC values for plotting
            fpr, tpr, roc_thresholds = roc_curve(lables_ls, raw_output_ls)
            roauc_sc = auc(fpr, tpr)

            precision_ls, recall_ls, pr_thresholds = precision_recall_curve(lables_ls, raw_output_ls)
            prauc_sc = average_precision_score(lables_ls, raw_output_ls)
            
            final_metrics = {"logit_outputs": raw_output_ls,
                             "label": lables_ls,
                             
                             "n_pos_labels": n_pos_labels,
                             "n_neg_labels": n_neg_labels,
                             "total sample cnt": total_samples,
                             
                             "roauc_fpr": list(fpr),
                             "roauc_tpr": list(tpr),
                             "roc_thresholds": list(roc_thresholds),
                             "roauc": roauc_sc,

                             "precision_ls": list(precision_ls),
                             "recall_ls": list(recall_ls),
                             "pr_thresholds":list(pr_thresholds),
                             "pr_auc": prauc_sc,
                             }
            
        return final_metrics