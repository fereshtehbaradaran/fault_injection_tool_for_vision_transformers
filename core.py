import random
import copy
from helperFunctions import bitflip
import torch


class faultInjectionModel:
    
    def __init__(self, model):
        
        self.original_model = model
        self.numberOfEncoderBlocks = len(list(list(model.children())[1].layers))
        self.corrupted_model = copy.deepcopy(self.original_model)
        
        
    
    def random_fault_in_conv(self):
        k, dim1, dim2, dim3 = self.original_model.conv_proj.weight.size()
        
        k, dim1, dim2, dim3 = random.randint(0, k - 1), random.randint(0, dim1 - 1), random.randint(0, dim2 - 1), random.randint(0, dim3 - 1)
        original_value = self.original_model.conv_proj.weight[k][dim1][dim2][dim3]
        faulty_value = bitflip(original_value)
        
        with torch.no_grad():
            self.corrupted_model.conv_proj.weight[k][dim1][dim2][dim3] = faulty_value
        
        return self.corrupted_model
    
    
    
    def get_random_location_encoders(self, layer_num = -1, qkv = None):
        if layer_num == -1:
            layer_num = random.randint(0, self.numberOfEncoders - 1)
        
        if qkv == None:
            qkv = random.randint(0, 2)
        
        dim1, dim2 = self.model.encoder.layers[layer_num].self_attention.in_proj_weight.size()
        
        return layer_num, random.randint(qkv*dim2, (qkv + 1)*dim2), random.randint(0, dim2)
    
    
    
    def random_fault_in_head(self):
        dim1, dim2 = self.original_model.heads.head.weight.size()
        
        dim1, dim2 = random.randin(0,dim1 - 1), random.randin(0,dim2 - 1)
        original_value = self.original_model.heads.head.weight[dim1][dim2]
        faulty_value = bitflip(original_value)
        
        with torch.no_grad():
            self.corrupted_model.heads.head.weight[dim1][dim2] = faulty_value
        
        return self.corrupted_model    
    
    
    
    def get_number_of_encoderblocks(self):
        return self.numberOfEncoderBlocks
    
    def change_original_model(self, new_model):
        self.original_model = new_model
        
    def get_corrupted_model(self):
        return self.corrupted_model
    
    def get_original_model(self):
        return self.original_model