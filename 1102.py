import os
import logging
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import logging
import torch
import numpy as np
from tqdm import tqdm
from scipy.optimize import fmin as scipy_optimizer
from scipy.stats import weibull_min
import csv
import pandas as pd
import math

from art.estimators.classification.keras import KerasClassifier
from art.estimators.classification.pytorch import PyTorchClassifier
from art.estimators.classification.tensorflow import TensorFlowClassifier
from art.metrics.metrics import empirical_robustness, clever_t, clever_u, clever_modified, loss_sensitivity, wasserstein_distance
from art.utils import load_mnist,load_cifar10
from ad_attack.adversarial_attack_method import adversarial_attack
from torchdiffeq import odeint_adjoint as odeint

BATCH_SIZE = 10
NB_TRAIN = 100
NB_TEST = 100

R_L1 = 40
R_L2 = 40
#R_L2 = 2
R_LI = 0.1
istraining = 1

def get_jacob(x,y,z):
    a = torch.Tensor([math.cos(y),-0.5,1.52*math.sin(-0.8*z),0,1,0,0,0,0])
    return a.view(3,3)

def mle(tensor_x):
    list_x = tensor_x.tolist()
    x = list_x[0]
    y = list_x[1]
    z = list_x[2]
    A = get_jacob(x,y,z)
    eigen = torch.linalg.eigvals(A)
    return eigen

def in_region(z):
    for k in range(-50,50):
      a = math.pi*(-5.0/8)+math.pi*k*2.5
      b = math.pi*k*2.5
      if a<z and z<b :
        return 1
    return 0

def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


def norm(dim):
    #return nn.GroupNorm(min(32, dim), dim)
    return nn.GroupNorm(min(1, dim), dim)

class odeSystem(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.nfe = 0

    def forward(self,t, input):
        if (istraining == 0):
          print(input)
          print(in_region(input.cpu().detach().tolist()[0][2]))
          np.savetxt("res.txt",input.cpu().detach().numpy()) 
        self.nfe += 1
        self.get_x_tensor = torch.tensor([[1.0],[0.0],[0.0]]).to(device)
        self.get_y_tensor = torch.tensor([[0.0],[1.0],[0.0]]).to(device)
        self.get_z_tensor = torch.tensor([[0.0],[0.0],[1.0]]).to(device)

        self.output_1_tensor = torch.tensor([[1., 0., 0.]]).to(device)
        self.output_2_tensor = torch.tensor([[0., 1., 0.]]).to(device)
        self.output_3_tensor = torch.tensor([[0., 0., 1.]]).to(device)
        
        x = torch.matmul(input,self.get_x_tensor)
        y = torch.matmul(input,self.get_x_tensor)
        z = torch.matmul(input,self.get_x_tensor)

        output = torch.matmul(y,self.output_1_tensor)+torch.matmul(torch.cos(z)- 0.1 * y - torch.sin(x),self.output_2_tensor)+torch.matmul(torch.ones(input.shape[0], 1).to(device),self.output_2_tensor)
        return output

    def string(self):
        return f'y = cos(z) - 0.1 y'

class Res_ode_System(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self,input):
        if (istraining == 0):
          print(input)
          print(in_region(input.cpu().detach().tolist()[0][2]))
          np.savetxt("res.txt",input.cpu().detach().numpy()) 
          # for individual_input in input:
          #   np.savetxt("res_eigen.txt",mle(individual_input.cpu().detach()).numpy())      
        shortcut = input
        self.get_x_tensor = torch.tensor([[1.0],[0.0],[0.0]]).to(device)
        self.get_y_tensor = torch.tensor([[0.0],[1.0],[0.0]]).to(device)
        self.get_z_tensor = torch.tensor([[0.0],[0.0],[1.0]]).to(device)

        self.output_1_tensor = torch.tensor([[1., 0., 0.]]).to(device)
        self.output_2_tensor = torch.tensor([[0., 1., 0.]]).to(device)
        self.output_3_tensor = torch.tensor([[0., 0., 1.]]).to(device)
        
        x = torch.matmul(input,self.get_x_tensor)
        y = torch.matmul(input,self.get_x_tensor)
        z = torch.matmul(input,self.get_x_tensor)
         #1.9 -0.8 -0.5
        output = torch.matmul(y,self.output_1_tensor)+torch.matmul(torch.cos(z)- 0.1 * y - torch.sin(x),self.output_2_tensor)+torch.matmul(torch.ones(input.shape[0], 1).to(device),self.output_2_tensor)
        return output + shortcut

    def string(self):
        return f'y = cos(z) - 0.1 y'

class ResBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(ResBlock, self).__init__()
        self.norm1 = norm(inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.norm2 = norm(planes)
        self.conv2 = conv3x3(planes, planes)

    def forward(self, x):
        shortcut = x

        out = self.relu(self.norm1(x))


        if self.downsample is not None:
            shortcut = self.downsample(out)

        out = self.conv1(out)
        out = self.norm2(out)
        out = self.relu(out)
        out = self.conv2(out)

        return out + shortcut


class ConcatConv2d(nn.Module):

    def __init__(self, dim_in, dim_out, ksize=3, stride=1, padding=0, dilation=1, groups=1, bias=True, transpose=False):
        super(ConcatConv2d, self).__init__()
        module = nn.ConvTranspose2d if transpose else nn.Conv2d
        self._layer = module(
            dim_in + 1, dim_out, kernel_size=ksize, stride=stride, padding=padding, dilation=dilation, groups=groups,
            bias=bias
        )

    def forward(self, t, x):
        tt = torch.ones_like(x[:, :1, :, :]) * t
        ttx = torch.cat([tt, x], 1)
        return self._layer(ttx)


class ODEfunc(nn.Module):

    def __init__(self, dim):
        super(ODEfunc, self).__init__()
        self.norm1 = norm(dim)
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = ConcatConv2d(dim, dim, 3, 1, 1)
        self.norm2 = norm(dim)
        self.conv2 = ConcatConv2d(dim, dim, 3, 1, 1)
        self.norm3 = norm(dim)
        self.nfe = 0

    def forward(self, t, x):
        self.nfe += 1
        out = self.norm1(x)
        out = self.relu(out)
        out = self.conv1(t, out)
        out = self.norm2(out)
        out = self.relu(out)
        out = self.conv2(t, out)
        out = self.norm3(out)
        return out


class ODEBlock(nn.Module):

    def __init__(self, odefunc):
        super(ODEBlock, self).__init__()
        self.odefunc = odefunc
        self.integration_time = torch.tensor([0,1]).float()

    def forward(self, x):
        self.integration_time = self.integration_time.type_as(x)
        out = odeint(self.odefunc, x, self.integration_time, rtol=1e-3, atol=1e-3)
        return out[1]

    @property
    def nfe(self):
        return self.odefunc.nfe

    @nfe.setter
    def nfe(self, value):
        self.odefunc.nfe = value


class Flatten(nn.Module):

    def __init__(self):
        super(Flatten, self).__init__()

    def forward(self, x):
        shape = torch.prod(torch.tensor(x.shape[1:])).item()
        return x.view(-1, shape)


class RunningAverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self, momentum=0.99):
        self.momentum = momentum
        self.reset()

    def reset(self):
        self.val = None
        self.avg = 0

    def update(self, val):
        if self.val is None:
            self.avg = val
        else:
            self.avg = self.avg * self.momentum + val * (1 - self.momentum)
        self.val = val


def get_mnist_loaders(data_aug=False, batch_size=64, test_batch_size=50, perc=1.0):
    if data_aug:
        transform_train = transforms.Compose([
            transforms.RandomCrop(28, padding=4),
            transforms.ToTensor(),
        ])
    else:
        transform_train = transforms.Compose([
            transforms.ToTensor(),
        ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
    ])

    train_loader = DataLoader(
        datasets.MNIST(root='.data/mnist', train=True, download=True, transform=transform_train), batch_size=batch_size,
        shuffle=True, num_workers=2, drop_last=True
    )

    train_eval_loader = DataLoader(
        datasets.MNIST(root='.data/mnist', train=True, download=True, transform=transform_test),
        batch_size=test_batch_size, shuffle=False, num_workers=2, drop_last=True
    )

    test_loader = DataLoader(
        datasets.MNIST(root='.data/mnist', train=False, download=True, transform=transform_test),
        batch_size=test_batch_size, shuffle=False, num_workers=2, drop_last=True
    )

    return train_loader, test_loader, train_eval_loader


def inf_generator(iterable):
    """Allows training with DataLoaders in a single infinite loop:
        for i, (x, y) in enumerate(inf_generator(train_loader)):
    """
    iterator = iterable.__iter__()
    while True:
        try:
            yield iterator.__next__()
        except StopIteration:
            iterator = iterable.__iter__()


def learning_rate_with_decay(batch_size, batch_denom, batches_per_epoch, boundary_epochs, decay_rates):
    initial_learning_rate = 0.1 * batch_size / batch_denom

    boundaries = [int(batches_per_epoch * epoch) for epoch in boundary_epochs]
    vals = [initial_learning_rate * decay for decay in decay_rates]

    def learning_rate_fn(itr):
        lt = [itr < b for b in boundaries] + [True]
        i = np.argmax(lt)
        return vals[i]

    return learning_rate_fn


def one_hot(x, K):
    return np.array(x[:, None] == np.arange(K)[None, :], dtype=int)


def accuracy(model, dataset_loader):
    total_correct = 0
    for x, y in dataset_loader:
        x = x.to(device)
        y = one_hot(np.array(y.numpy()), 10)

        target_class = np.argmax(y, axis=1)
        predicted_class = np.argmax(model(x).cpu().detach().numpy(), axis=1)
        total_correct += np.sum(predicted_class == target_class)
    return total_correct / len(dataset_loader.dataset)



def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def makedirs(dirname):
    if not os.path.exists(dirname):
        os.makedirs(dirname)


def get_logger(logpath, filepath, package_files=[], displaying=True, saving=True, debug=False):
    logger = logging.getLogger()
    if debug:
        level = logging.DEBUG
    else:
        level = logging.INFO
    logger.setLevel(level)
    if saving:
        info_file_handler = logging.FileHandler(logpath, mode="a")
        info_file_handler.setLevel(level)
        logger.addHandler(info_file_handler)
    if displaying:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        logger.addHandler(console_handler)
    logger.info(filepath)
    with open(filepath, "r") as f:
        logger.info(f.read())

    for f in package_files:
        logger.info(f)
        with open(f, "r") as package_f:
            logger.info(package_f.read())

    return logger

def save_grad(save):
    def hook(grad):
        # note: clear gradient after saving it each time
        save['grads'] = grad.detach().clone()
        grad.data.zero_()
    return hook


if __name__ == '__main__':
  network_list = ['resnet','odenet']
  for network in network_list:
        istraining = 1
        number_of_epochs = 5
        print(network)
        downsampling_method = 'res'

        device = torch.device('cuda:' + str(0) if torch.cuda.is_available() else 'cpu')

        is_odenet = network == 'odenet'

        if downsampling_method == 'conv':
            downsampling_layers = [
                nn.Conv2d(1, 64, 3, 1),
                norm(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, 4, 2, 1),
                norm(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, 4, 2, 1),
            ]
        elif downsampling_method == 'res':
            downsampling_layers = [
                nn.Conv2d(1, 64, 3, 1),
                ResBlock(64, 64, stride=2, downsample=conv1x1(64, 64, 2)),
                ResBlock(64, 64, stride=2, downsample=conv1x1(64, 64, 2)),
                Flatten(),
                nn.Linear(3136,3) #1102
            ]

        #odefunc = ODEfunc(64)

        #feature_layers = [ODEBlock(odefunc)for _ in range(6)] if is_odenet else [ResBlock(64, 64) for _ in range(6)]
        #feature_layers = [ODEBlock(odefunc)] if is_odenet else [ResBlock(64, 64)]
        feature_layers =  [ODEBlock(odeSystem())] if is_odenet else [Res_ode_System()]
        #fc_layers = [nn.Linear(3,64),norm(64), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((1, 1)), Flatten(), nn.Linear(64, 10)]
        fc_layers = [nn.Linear(3,64),norm(64), nn.ReLU(inplace=True), nn.Linear(64, 10)]

        model = nn.Sequential(*downsampling_layers, *feature_layers, *fc_layers).to(device)
        

        criterion = nn.CrossEntropyLoss().to(device)

        train_loader, test_loader, train_eval_loader = get_mnist_loaders(
            True, 128, 1
        )

        data_gen = inf_generator(train_loader)
        batches_per_epoch = len(train_loader)

        lr_fn = learning_rate_with_decay(
            128, batch_denom=128, batches_per_epoch=batches_per_epoch, boundary_epochs=[60, 100, 140],
            decay_rates=[1, 0.1, 0.01, 0.001]
        )

        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

        best_acc = 0
        batch_time_meter = RunningAverageMeter()
        f_nfe_meter = RunningAverageMeter()
        b_nfe_meter = RunningAverageMeter()
        end = time.time()

        for itr in range(number_of_epochs * batches_per_epoch):
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_fn(itr)

            optimizer.zero_grad()
            x, y = data_gen.__next__()
            x = x.to(device)
            y = y.to(device)
            
            logits = model(x)

            loss = criterion(logits, y)


            if is_odenet:
                nfe_forward = feature_layers[0].nfe
                feature_layers[0].nfe = 0

            loss.backward()
            optimizer.step()

            if is_odenet:
                nfe_backward = feature_layers[0].nfe
                feature_layers[0].nfe = 0

            batch_time_meter.update(time.time() - end)
            if is_odenet:
                f_nfe_meter.update(nfe_forward)
                b_nfe_meter.update(nfe_backward)
            end = time.time()

            if itr % batches_per_epoch == 0:
                with torch.no_grad():
                    train_acc = accuracy(model, train_eval_loader)
                    val_acc = accuracy(model, test_loader)
                    if val_acc > best_acc:
                        #torch.save({'state_dict': model.state_dict()}, os.path.join('./experiment', 'model.pth'))
                        best_acc = val_acc
                    print(
                        "Epoch {:04d} | Time {:.3f} ({:.3f}) | NFE-F {:.1f} | NFE-B {:.1f} | "
                        "Train Acc {:.4f} | Test Acc {:.4f}".format(
                            itr // batches_per_epoch, batch_time_meter.val, batch_time_meter.avg, f_nfe_meter.avg,
                            b_nfe_meter.avg, train_acc, val_acc
                        )
                    )
        torch.save(model.state_dict(), "./"+network)
        # hidden = model.downsampling_layers(x)
        istraining = 0
        print("----------------------start to print-------------------")
        # model(x)
        fgsm1 = 0 if False else adversarial_attack(1000,model,test_loader,0.15,0.15,1)
  
        # fgsm3 = 0 if False else adversarial_attack(1000,model,test_loader,0.3,0.3,1)
        # fgsm5 = 0 if False else adversarial_attack(1000,model,test_loader,0.5,0.5,1)
        # pgd2 = 0 if True else adversarial_attack(1000,model,test_loader,0.2,0.04,10)
        # pgd3 = 0 if True else adversarial_attack(1000,model,test_loader,0.3,0.06,10)
        # black = 0 if True else adversarial_attack(1000,model,test_loader,0.4,0.05,35,isblackbox=True)
        # print("FGSM 0.15: %f FGSM 0.3: %f, FGSM 0.5: %f PGD 0.2: %f  PGD 0.3: %f black: %f" %(fgsm1,fgsm3,fgsm5,pgd2,pgd3,black))




      









