import random

'''
@ any 
@ conv2d
encoderblocks
    @ key
    @ query
    @ value
@ head

each encoder layer
linear functions
layer norms
GELU
Droput
'''


class faultyModel_VIT:
    def __init__(self, model):
        
        self.original_model = model
        self.numberOfEncoders = len(list(list(model.children())[1].layers))
        
        self.corrupted_model = None
    
    
    def get_random_location_conv(self):
        k, dim1, dim2, dim3 = self.original_model.conv_proj.weight.size()
        
        return random.randint(0, k - 1), random.randint(0, dim1 - 1), random.randint(0, dim2 - 1), random.randint(0, dim3 - 1)
    
    
    def get_random_location_encoders(self, layer_num = -1, qkv = None):
        if layer_num == -1:
            layer_num = random.randint(0, self.numberOfEncoders - 1)
        
        if qkv == None:
            qkv = random.randint(0, 2)
        
        dim1, dim2 = self.model.encoder.layers[layer_num].self_attention.in_proj_weight.size()
        
        return layer_num, random.randint(qkv*dim2, (qkv + 1)*dim2), random.randint(0, dim2)
    
    
    
    def get_random_location_head(self):
        dim1, dim2 = self.model.heads.head.weight.size()
        
        return random.randin(0,dim1 - 1), random.randin(0,dim2 - 1)