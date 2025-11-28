import torch
from base import BaseVAE
import torch.nn as nn
import torch.nn.functional as F
from typing import List,Callable,Union,Any,TypeVar,Tuple
Tensor=TypeVar("torch.tensor")


class VAE(BaseVAE):
    def __init__(self,in_channels:int,latent_dim:int,kl_weight:float,hidden_dims:List=None) -> None:
        super(BaseVAE,self).__init__()
        self.latent_dim=latent_dim
        self.kl_weight=kl_weight

        modules=[]
        if hidden_dims is None:
            hidden_dims=[32,64,128,256,512]

        for h_dim in hidden_dims:
            modules.append(nn.Sequential(nn.Conv2d(in_channels,out_channels=h_dim,kernel_size=3,stride=2,padding=1),
                                         nn.BatchNorm2d(h_dim),
                                         nn.LeakyReLU()))
            in_channels=h_dim
        
        self.encoder=nn.Sequential(*modules)
        self.fc_mu=nn.Linear(hidden_dims[-1]*1,latent_dim)
        self.fc_logvar=nn.Linear(hidden_dims[-1]*1,latent_dim)


        modules=[]

        self.decoder_input=nn.Linear(latent_dim,hidden_dims[-1]*1)

        hidden_dims.reverse()

        for i in range(len(hidden_dims)-1):
            modules.append(nn.Sequential(nn.ConvTranspose2d(hidden_dims[i],hidden_dims[i+1],kernel_size=3,stride=2,padding=1,output_padding=1),
                                         nn.BatchNorm2d(hidden_dims[i+1]),
                                         nn.LeakyReLU()))
        
        self.decoder=nn.Sequential(*modules)

        self.final_layer=nn.Sequential(nn.ConvTranspose2d(hidden_dims[-1],hidden_dims[-1],kernel_size=3,stride=2,padding=1,output_padding=1),
                                       nn.BatchNorm2d(hidden_dims[-1]),
                                       nn.LeakyReLU(),
                                       nn.Conv2d(hidden_dims[-1],out_channels=1,kernel_size=3,padding=1),
                                       nn.Tanh())
    def encode(self,input:Tensor) -> List[Tensor]:
        """
        input: B*C*H*W
        """
        result=self.encoder(input)

        result=torch.flatten(result,start_dim=1)#从索引1的维度开始展平，第0维保持不变
        
        mu=self.fc_mu(result)
        log_var=self.fc_logvar(result)

        return [mu,log_var]
    
    def decode(self,z:Tensor)->Tensor:
        '''
        z:B*D
        return:B*C*H*W
        '''

        result=self.decoder_input(z)
        result=result.view(-1,512,1,1)
        result=self.decoder(result)
        result=self.final_layer(result)

        return result
    
    def reparameterize(self,mu:Tensor,logvar:Tensor) -> Tensor:
        '''
        mu:B*D
        logvar:B*D
        return:B*D
        
        '''
        std=torch.exp(logvar)
        eps=torch.randn_like(std)

        return eps*std+mu
    
    def forward(self,input:Tensor,**kwargs) ->List[Tensor]:
        """
        input : [BxCxHxW]
        
        """
        mu,logvar=self.encode(input)
        z=self.reparameterize(mu,logvar)
        return [self.decode(z),input,mu,logvar]
    

    def loss_function(self,*args,**kwargs) ->dict:

        recons=args[0]
        input=args[1]
        mu=args[2]
        logvar=args[3]

        recons_loss=F.mse_loss(recons,input)#默认reduction="mean"；对整个batch的样本求了平均；"none"不聚合，返回批量的单个样本的损失张量
        kl_loss=torch.mean(0.5*torch.sum(mu**2+logvar.exp()-logvar-1,dim=1),dim=0)
        loss=recons_loss+kl_loss*self.kl_weight
        
        return {"loss":loss,"Reconstruction_Loss":recons_loss.detach(),"KL Loss":kl_loss.detach()}
    

    def sample(self,num_samples:int,device:int,**kwargs):

        z=torch.randn((num_samples,self.latent_dim))

        z=z.to(device)

        samples=self.decode(z)

        return samples
    
    def generate(self,x:Tensor,**kwargs) -> Tensor:
        """
        give an input image x, return the reconstructed image
        x:[BxCxHxW]
        return:[BxCxHxW]
        """

        return self.forward(x)[0]