import torch.nn as nn
from abc import abstractmethod #从Python标准库的abc（抽象基类）模块导入abstractmethod装饰器，用于标签类方法为抽象方法，要求子类必须实现这些方法
from typing import List,Callable,Union,Any,TypeVar,Tuple#从typing模块在导入多个常用的类型提示工具。TypeVar用于定义泛型类型变量；代表一种不确定但是有约束的类型
Tensor=TypeVar("torch.tensor")

class BaseVAE(nn.Module):
    def __init__(self) -> None:#函数注解的一部分，用于指定函数的返回值类型为None；本身不影响代码运行，即使标准了-> None，函數仍然可以返回其他值
        super(BaseVAE,self).__init__()

    def encode(self,input: Tensor) -> List[Tensor]:#返回由Tensor元素组成的列表
        raise NotImplementedError
    
    def decode(self,input: Tensor) -> Any:
        raise NotImplementedError
    
    def sample(self,batch_size:int,device:int,**kwargs) -> Tensor:
        raise NotImplementedError
    
    def generate(self,x:Tensor,**kwargs) -> Tensor:
        raise NotImplementedError
    
    @abstractmethod
    def forward(self,*input:Tensor) -> Tensor:
        pass

    @abstractmethod
    def loss_function(self,*input:Any,**kwargs) -> Tensor:
        pass
