from struct import pack,unpack
import random
from math import prod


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
    
    fs = pack('f',x)  # Convert the float to its byte representation
    bval = list(unpack('BBBB',fs))
    [q,r] = divmod(pos,8) # Determine which byte and which bit within that byte to flip
    
    bval[q] ^= 1 << r # Flip the selected bit
    fs = pack('BBBB', *bval)
    fnew=unpack('f',fs)
    
    return fnew[0] 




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