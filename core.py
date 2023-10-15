import random
import copy
from helperFunctions import bitflip
import torch



class faultInjectionModel:
    """
    This class is designed for performing fault injection experiments on Vision Transformer (ViT) models.
    It provides various methods to inject faults into specific layers of a given neural network model, including:
    - Convolutional Layers (`random_fault_in_conv`)
    - Layer Normalization Layers (`random_fault_in_layer_norm`)
    - Linear Layers (`random_fault_in_linear`)
    - Query, Key, Value (QKV) Layers (`random_fault_in_qkv`)
    - Head Layers (`random_fault_in_head`)

    Each method randomly selects a weight tensor element from the specified layer and alters it using a bitflip operation.
    The class maintains both the original and the corrupted versions of the model to facilitate comparison and analysis.

    Attributes:
    - original_model: The original, unaltered PyTorch model
    - corrupted_model: A deep copy of the original model, subjected to fault injection
    - numberOfEncoderBlocks: The total number of encoder blocks in the model, calculated dynamically

    Methods:
    - get_number_of_encoderblocks: Returns the total number of encoder blocks
    - change_original_model: Allows for replacing the original model
    - get_corrupted_model: Returns the current state of the corrupted model
    - get_original_model: Returns the current state of the original model
    """
    
    def __init__(self, model):
        
        self.original_model = model
        self.numberOfEncoderBlocks = len(list(list(model.children())[1].layers))
        self.corrupted_model = copy.deepcopy(self.original_model)
        self.log = {}
        
        
    
    def random_fault_in_conv(self):
        """
        Injects a random fault into a random weight in the conv_proj layer
        of the VIT model.
        
        Returns:
            corrupted_model (torch.nn.Module): The model with the fault injected.
        """
        
        if not hasattr(self.original_model, 'conv_proj'):
            raise AttributeError("The model does not have a conv2D layer.")
        
        k, dim1, dim2, dim3 = self.original_model.conv_proj.weight.size()
        
        rand_k, rand_dim1, rand_dim2, rand_dim3 = random.randint(0, k - 1), random.randint(0, dim1 - 1), random.randint(0, dim2 - 1), random.randint(0, dim3 - 1)
        original_value = self.original_model.conv_proj.weight[rand_k][rand_dim1][rand_dim2][rand_dim3]
        faulty_value, pos = bitflip(original_value)
        self.log_corrupted_bit(pos)
        
        with torch.no_grad():
            self.corrupted_model.conv_proj.weight[rand_k][rand_dim1][rand_dim2][rand_dim3] = faulty_value
        
        return self.corrupted_model
    
    
    
    def random_fault_in_layer_norm(self, block_number):
        """
        Injects a random fault into a random weight in a LayerNorm layer
        of a given encoder block in the VIT model.
        
        Returns:
            corrupted_model (torch.nn.Module): The model with the fault injected.
        """
        
        if block_number == -1:
            block_number = random.randint(0, self.numberOfEncoderBlocks)
            
            
        if block_number == self.numberOfEncoderBlocks:
            dim = self.original_model.encoder.ln.weight.size()[0]
            
            rand_dim = random.randint(0, dim - 1)
            original_value = self.original_model.encoder.ln.weight[rand_dim]
            faulty_value, pos = bitflip(original_value)
            self.log_corrupted_bit(pos)
        
            with torch.no_grad():
                self.corrupted_model.encoder.ln.weight[rand_dim] = faulty_value
                
                
        
        elif block_number >= 0 and block_number <= self.numberOfEncoderBlocks:
            ln_num = random.randint(1,2)
            dim = getattr(self.original_model.encoder.layers[block_number], f'ln_{ln_num}').weight.size()[0]
            
            rand_dim = random.randint(0, dim - 1)
            original_value = getattr(self.original_model.encoder.layers[block_number], f'ln_{ln_num}').weight[rand_dim]
            faulty_value, pos = bitflip(original_value)
            self.log_corrupted_bit(pos)
            
            with torch.no_grad():
                getattr(self.corrupted_model.encoder.layers[block_number], f'ln_{ln_num}').weight[rand_dim] = faulty_value
            
        
        else:
            raise ValueError("Invalid block number provided.")
        
        
        return self.corrupted_model
    
    
        
    def random_fault_in_linear(self, block_number):
        """
        Injects a random fault into a random weight in a linear layer
        of a given encoder block in the VIT model.
        
        Returns:
            corrupted_model (torch.nn.Module): The model with the fault injected.
        """
        
        if block_number == -1:
            block_number = random.randint(0, self.numberOfEncoderBlocks - 1)
            
        if block_number >= 0 and block_number <= self.numberOfEncoderBlocks:
            mlp_num = random.randint(0, 1) * 3
            dim1 , dim2 = self.original_model.encoder.layers[block_number].mlp[mlp_num].weight.size()
            
            rand_dim1, rand_dim2 = random.randint(0, dim1 - 1), random.randint(0, dim2 - 1)
            original_value = self.original_model.encoder.layers[block_number].mlp[mlp_num].weight[rand_dim1][rand_dim2]
            faulty_value, pos = bitflip(original_value)
            self.log_corrupted_bit(pos)
            
            with torch.no_grad():
                self.corrupted_model.encoder.layers[block_number].mlp[mlp_num].weight[rand_dim1][rand_dim2] = faulty_value
            
        else:
            raise ValueError("Invalid block number provided.")
        
        
        return self.corrupted_model
            
            
            
    
    def random_fault_in_qkv(self, block_number, types = []):
        """
        Injects a random fault into a random weight in the Query, Key, or Value weights
        of a given encoder block's self-attention layer.
        
        Returns:
            corrupted_model (torch.nn.Module): The model with the fault injected.
        """
        
        if block_number == -1:
            block_number = random.randint(0, self.numberOfEncoderBlocks - 1)
            
            
        if block_number >= 0 and block_number <= self.numberOfEncoderBlocks:
            
            qkv_choice = None
            
            if not types or all(t in types for t in ["query", "key", "value"]):
                qkv_choice = random.randint(0, 2)
                
            else:
                valid_types = [t for t in ["query", "key", "value"] if t in types]
                
                if not valid_types:
                    raise ValueError("Invalid QKV types provided.")
                
                qkv_choice = valid_types[random.randint(0, len(valid_types) - 1)]
            
            # Map to numeric index: "query"->0, "key"->1, "value"->2
            qkv_map = {"query": 0, "key": 1, "value": 2}
            qkv_index = qkv_map.get(qkv_choice, qkv_choice)
            
            dim1, dim2 = self.original_model.encoder.layers[block_number].self_attention.in_proj_weight.size()
            rand_dim1 = random.randint(qkv_index * dim2, (qkv_index + 1) * dim2 - 1)
            rand_dim2 = random.randint(0, dim2 - 1)
            
            original_value = self.original_model.encoder.layers[block_number].self_attention.in_proj_weight[rand_dim1][rand_dim2]
            faulty_value, pos = bitflip(original_value)
            self.log_corrupted_bit(pos)
            
            with torch.no_grad():
                self.corrupted_model.encoder.layers[block_number].self_attention.in_proj_weight[rand_dim1][rand_dim2] = faulty_value
                
            
        else:
            raise ValueError("Invalid block number provided.")
        
        
        return self.corrupted_model
    
    
    
    
    def random_fault_in_head(self):
        """
        Injects a random fault into a random weight in the head layer
        of the VIT model.
        
        Returns:
            corrupted_model (torch.nn.Module): The model with the fault injected.
        """
        
        if not hasattr(self.original_model.heads, 'head'):
            raise AttributeError("The model does not have a heads.head layer.")
        
        dim1, dim2 = self.original_model.heads.head.weight.size()
        
        rand_dim1, rand_dim2 = random.randint(0, dim1 - 1), random.randint(0, dim2 - 1)
        original_value = self.original_model.heads.head.weight[rand_dim1][rand_dim2]
        faulty_value, pos = bitflip(original_value)
        self.log_corrupted_bit(pos)
        
        with torch.no_grad():
            self.corrupted_model.heads.head.weight[rand_dim1][rand_dim2] = faulty_value
        
        return self.corrupted_model    
    
    
    
    def get_number_of_encoderblocks(self):
        return self.numberOfEncoderBlocks
    
    
    def change_original_model(self, new_model):
        self.original_model = new_model
        
        
    def get_corrupted_model(self):
        return self.corrupted_model
    
    
    def get_original_model(self):
        return self.original_model
    

    def log_corrupted_bit(self, pos):
        self.log[pos] = self.log.get(pos, 0) + 1

    def get_logs(self):
        return self.log