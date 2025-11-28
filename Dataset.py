from torch.utils.data import Dataset,DataLoader
import os
import torchvision.transforms as transforms
from PIL import Image
import random
import math
import argparse
##自己设计一种新的数据增强方式，继承object，在__call__方法在完成相应操作
class RandomErasing(object):
    def __init__(self,probability=0.5,sl=0.02,sh=0.4,r1=0.3,mean=[0.4914,0.4822,0.4465]):
        self.probability=probability
        self.mean=mean
        self.sl=sl
        self.sh=sh
        self.r1=r1

    def __call__(self,img):
        if random.uniform(0,1)>self.probability:
            return img
        for attempt in range(100):
            area=img.size()[1]*img.size()[2]
            target_area=random.uniform(self.sl,self.sh)*area
            aspect_ratio=random.uniform(self.r1,1/self.r1)
            h=int(round(math.sqrt(target_area*aspect_ratio)))
            w=int(round(math.sqrt(target_area/aspect_ratio)))

            if w<img.size()[2] and h<img.size()[1]:
                x1=random.randint(0,img.size()[1]-h)
                y1=random.randint(0,img.size()[2]-w)
                if img.size()[0]==3:
                    img[0,x1:x1+h,y1:y1+w]=self.mean[0]
                    img[1,x1:x1+h,y1:y1+w]=self.mean[1]
                    img[2,x1:x1+h,y1:y1+w]=self.mean[2]
                else:
                    img[0,x1:x1+h,y1:y1+w]=self.mean[0]
                return img
        return img
    




class classdataset(Dataset):
    '''Dataset的作用:将任意格式的数据，通过读取，预处理或者数据增强后以tensor的形式输出，其中任意格式的数据指可能是以文件夹名作为类别的形式，或者以txt文件存储图片地址的形式，或视频，或十几帧图像作为一分样本的形式。
    而输出则指的是经过处理后的一个batch的tensor格式数据和对应标签'''
    def __init__(self,data_folder,hight,width,pad,probability,training=False):
        self.data_folder=data_folder
        self.training=training
        self.filenames=[]
        self.labels=[]
        all_sample=os.listdir(data_folder)
        for sample in all_sample:
            flag,_,label=sample.replace(".jpg","").split("_")
            if flag=="training" and training:
                self.filenames.append(os.path.join(data_folder,sample))
                self.labels.append(int(label))
            elif flag !="training" and not training:
                self.filenames.append(os.path.join(data_folder,sample))
                self.labels.append(int(label))
            else:
                pass
        transform_train_list=[transforms.Resize((hight,width),interpolation=3),
                              transforms.Pad(pad,padding_mode="edge"),
                              transforms.RandomCrop(hight+pad,width+pad),
                              transforms.RandomHorizontalFlip(),
                              transforms.ToTensor(),
                              transforms.Normalize([0.1307],[0.3081]),#单通道
                              #transforms.Normalize([0.485,0.456,0.406],[0.228,0.224,0.225]),#RGB三通道
                              RandomErasing(probability=probability,mean=[0.0,0.0,0.0])]
        self.transform_train=transforms.Compose(transform_train_list)
        transform_test_list=[transforms.Resize((hight,width),interpolation=3),
                              transforms.Pad(pad,padding_mode="edge"),
                              transforms.RandomCrop(hight+pad,width+pad),
                            transforms.ToTensor(),
                             #transforms.Normalize([0.485,0.456,0.406],[0.228,0.224,0.225])
                             transforms.Normalize([0.1307],[0.3081])
                             ]
        self.transform_test=transforms.Compose(transform_test_list)
    
    def __getitem__(self,index):
        image=Image.open(self.filenames[index])
        label=self.labels[index]
        data=self.proprecess(image)
        return data,label
    
    def __len__(self):
        return len(self.filenames)
    
    def proprecess(self,image):
        if self.training:
            return self.transform_train(image)
        else:
            return self.transform_test(image)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--h",type=int,default=28,help="H")
    parser.add_argument("--w",type=int,default=28,help="W")
    parser.add_argument("--pad",type=int,default=4,help="Pad")
    parser.add_argument("--probability",type=float,default=0.5,help="erase prob")
    opt=parser.parse_args()
    data_folder=r"D:\Python_project\DIDL\data\mnist"
    train_dataset=classdataset(data_folder=data_folder,hight=opt.h,width=opt.w,pad=opt.pad,probability=opt.probability,training=True)
    train_dataloader=DataLoader(train_dataset,batch_size=16,shuffle=False)
    print("there are total %s batches for train "%(len(train_dataloader)))
    for i,(data,label) in enumerate(train_dataloader):
        print(data.size(),label.size())
        break

