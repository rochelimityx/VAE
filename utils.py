import torch
import numpy as np
import random



def set_seed_everywhere(seed):
    torch.manual_seed(seed) #为Pytorch的CPU随机数生成器设置种子（作用：权重初始化，dropout，数据打乱依赖随机数）
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)#若当前环境有可以的GPU，为所有的GPU的随机数生成器设置种子
    np.random.seed(seed)#为numpy库的随机数生成器设置种子
    random.seed(seed)#为标准库random的随机数生成器设置种子

class Accumulator(object):
    def __init__(self,n):
        self.data=[0.0]*n
    
    def add(self,*args):
        self.data=[a+float(b) for a,b in zip(self.data,args)]
    
    def __getitem__(self,idx):
        return self.data[idx]