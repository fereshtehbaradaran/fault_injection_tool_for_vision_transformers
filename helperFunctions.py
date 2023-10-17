from struct import pack,unpack
import random
from math import prod
from errors import ScenarioConflictError


def bitflip(x):
    """
    Flip a random bit in the binary representation of a given float number x.
    Assumes that the float is a 32-bit single-precision number.
    
    Parameters:
    x (float): The input float number
    
    Returns:
    float: The float number after flipping one bit
    """
    
    if x != x:  # Check for NaN
        return x
    
    if x in [float("inf"), float("-inf")]:  # Check for Infinity
        return x
    
    
    numberOfBits = 32
    pos = random.randint(0, numberOfBits - 1)

    # while pos == 30:
    #     pos = random.randint(0, numberOfBits - 1)
    
    fs = pack('f',x)  # Convert the float to its byte representation
    bval = list(unpack('BBBB',fs))
    [q,r] = divmod(pos,8) # Determine which byte and which bit within that byte to flip
    
    bval[q] ^= 1 << r # Flip the selected bit
    fs = pack('BBBB', *bval)
    fnew=unpack('f',fs)
    
    return fnew[0], pos




def calculateNumberOfAllBits(model):
    """
    Calculate the total number of bits in a PyTorch model.
    Assumes each parameter is a 32-bit float.
    
    Parameters:
    model (torch.nn.Module): The input PyTorch model
    
    Returns:
    int: The total number of bits in the model
    """
    
    numberOfAllParams = 0
    
    for name, param in model.named_parameters():
        numberOfAllParams += prod(param.size())
    
    total_bits = numberOfAllParams * 32
    
    return total_bits



def check_layer_number(layer_number, layer_types):
    """
    Validates that the given layer number and layer types do not conflict.
    
    Parameters:
        layer_number (int): The layer number to validate. -1 indicates a random layer.
        layer_types (list): List of layer types to consider.
        
    Returns:
        int: The validated layer number.
        
    Raises:
        ScenarioConflictError: If the layer number and types are conflicting.
    """
    
    if layer_number == -1:
        
        while layer_number == -1:
            layer_number = random.randint(0, 2)
            
            if (layer_number == 0 and ("conv2D" not in layer_types and len(layer_types) != 0))\
            or ( layer_number == 2 and ("linear" not in layer_types and len(layer_types) != 0))\
            or (layer_number == 1 and (layer_types == ["conv2D"])):
                
                layer_number = -1
                

    elif layer_number not in [0, 1, 2] \
            or (layer_number == 0 and ("conv2D" not in layer_types and len(layer_types) != 0)) \
            or (layer_number == 2 and ("linear" not in layer_types and len(layer_types) != 0)) \
            or (layer_number == 1 and layer_types == ["conv2D"]):
        
        raise ScenarioConflictError("Invalid layer number or conflicting layer types.")
    
    return layer_number