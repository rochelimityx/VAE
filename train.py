from Dataset import classdataset
import torch
import torch.optim as optim
import torch.nn as nn
import hydra
from pathlib import Path
import os
from utils import set_seed_everywhere,Accumulator
import wandb
from torch.utils.data import DataLoader
import warnings
warnings.filterwarnings("ignore")


class WorkSpace(object):
    def __init__(self,cfg):
        self.work_dir=Path.cwd()#获取当前工作目录的路径
        print(f"workspace : ",{self.work_dir})
        os.environ["DEVICE"]=cfg.device
        self.cfg=cfg
        self.device=torch.device(cfg.device)
        set_seed_everywhere(cfg.seed)
        self.setup()
        train_dataset=classdataset(cfg.data_path,cfg.hight,cfg.width,cfg.pad,cfg.probability,training=True)
        eval_dataset=classdataset(cfg.data_path,cfg.hight,cfg.width,cfg.pad,cfg.probability,training=False)
        self.train_dataloader=DataLoader(train_dataset,batch_size=cfg.train_batch_size,num_workers=cfg.num_workers,shuffle=True)
        self.eval_dataloader=DataLoader(eval_dataset,batch_size=cfg.val_batch_size,num_workers=cfg.num_workers,shuffle=False)
        self.model=hydra.utils.instantiate(cfg.algo).to(self.device)
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=cfg.lr)

    def setup(self):
        if self.cfg.use_wandb:
            exp_name="_".join([self.cfg.experiment,str(self.cfg.seed)])
            wandb.init(project="generative model",group="series of VAE",name=exp_name,config=dict(self.cfg),save_code=True)#wandb使用的体现（一）:project定义所属的项名称；group分组管理；name为当前实验指定唯一名称；将配置对象self.cfg上传到wandb；自动保存当前实验运行的代码快照，与实验结果绑定（代码版本管理）
    def train(self,start_epoch=0):
        self.model.train(True)
        for epoch in range(start_epoch,self.cfg.num_epochs):
            metric=Accumulator(4)#累计训练损失、重构损失、KL散度损失
            print(" -----------------------------------Epoch {}/{}----------------------------".format(epoch+1,self.cfg.num_epochs))
            for i,(real_img,labels) in enumerate(self.train_dataloader):
                real_img=real_img.to(self.device)
                self.optimizer.zero_grad()
                results=self.model.forward(real_img)
                train_batch_loss=self.model.loss_function(*results)
                l=train_batch_loss["loss"]
                l.backward()
                self.optimizer.step()
                metric.add(train_batch_loss["loss"].detach().cpu()*labels.shape[0],train_batch_loss["Reconstruction_Loss"].detach().cpu()*labels.shape[0],train_batch_loss["KL Loss"].detach().cpu()*labels.shape[0],labels.shape[0])
            train_loss= metric[0] / metric[3]
            train_recon_loss = metric[1] / metric[3]
            train_kl_loss = metric[2] / metric[3]
            train_log_dict={
                        "loss":train_loss,
                        "Reconstruction_Loss": train_recon_loss,
                        "KL Loss": train_kl_loss}
            print(f"Train Loss: {train_log_dict['loss']}, Recon: {train_log_dict['Reconstruction_Loss']}, KL: {train_log_dict['KL Loss']}")
            val_log_dict = self.eval(epoch)
            wandb.log({**train_log_dict,**val_log_dict},step=epoch)#注意从字典中迭代键值对使用.items()方法
        wandb.finish()

    def eval(self,epoch):
        self.model.eval()
        metric=Accumulator(4)
        original_images=[]
        reconstructed_images=[]
        with torch.no_grad():
            for i,(real_img,labels) in enumerate(self.eval_dataloader):
                real_img=real_img.to(self.device)
                results=self.model.forward(real_img)
                val_batch_loss=self.model.loss_function(*results)
                metric.add(val_batch_loss["loss"].detach().cpu() * labels.shape[0],
                           val_batch_loss["Reconstruction_Loss"].detach().cpu() * labels.shape[0],
                           val_batch_loss["KL Loss"].detach().cpu() * labels.shape[0],
                           labels.shape[0])
                if i==0 and epoch %20==0:
                    recons_img =results[0].detach().cpu()
                    real_img=real_img.cpu()
                    num_to_log=min(real_img.shape[0],8)
                    for idx in range(num_to_log):
                        original_images.append(wandb.Image(real_img[idx],caption=f" Original_{idx}"))
                        reconstructed_images.append(wandb.Image(recons_img[idx],caption=f"Recon_{idx}"))
                    num_samples_to_gen = min(self.cfg.val_batch_size, 16)
                    generated_samples = self.model.sample(num_samples_to_gen, self.device).cpu()
                    generated_images = [wandb.Image(img, caption=f"Generated_{idx}") for idx, img in enumerate(generated_samples)]
                    # 单独记录图像 (推荐)
                    wandb.log({"Originals": original_images,"Reconstructed": reconstructed_images,"Generated": generated_images}, step=epoch)
        # 准备验证日志字典 (不包含图像)

        val_loss_val = metric[0] / metric[3]
        val_recon_loss_val = metric[1] / metric[3]
        val_kl_loss_val = metric[2] / metric[3]
        val_log_dict = {
            "val_loss": val_loss_val,
            "val_recon_loss": val_recon_loss_val,
            "val_kl_loss": val_kl_loss_val,
        }
        print(f"Val Loss:   {val_loss_val:.4f}, Recon: {val_recon_loss_val:.4f}, KL: {val_kl_loss_val:.4f}")

        self.model.train(True) # 恢复训练模式
        return val_log_dict

    def save_snapshot(self):
        snapshot=self.work_dir/"snapshot.pt"
        keys_to_save=["algo","epoch"]
        payload={k:self.__dict__[k] for k in keys_to_save}
        with snapshot.open("wb") as f:
            torch.save(payload,f)
    def load_snapshot(self):
        snapshot=self.work_dir/"snapshot.pt"
        with snapshot.open("rb") as f: #with语句确保文件使用后自动关闭，避免资源泄露。"rb"是以二进制只读模式打开快照文件
            payload=torch.load(f)#从打开的文件对象f中读取保存的数据（通常是字典类型，包含模型参数，优化器状态，训练步数等）
        
        for k,v in payload.items():
            self.__dict__[k]=v #将快照中的数据恢复到当前类实例中

#config_path表示配置文件所在的路径；config_name表示配置文件文件名，不包含后缀
@hydra.main(config_path="cfgs",config_name="config")
def main(cfg):
    from train import WorkSpace as W
    root_dir=Path.cwd()
    workspace=W(cfg)
    snapshot = root_dir/ "snapshot.pt" #pathlib的路径拼接法
    #检查快照是否存在，存在则提示从该快照恢复训练。核心作用：实现训练状态的"断点续训"。
    if snapshot.exists():#拼接后仍是Path对象，可直接调用其方法；如exists()检查是否存在。
        print(f"resuming : {snapshot}")
        workspace.load_snapshot()
    workspace.train()

if __name__=="__main__":
    main()