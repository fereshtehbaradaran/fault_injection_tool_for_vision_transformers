from scenario import *
import random
from errors import *
from core import *
from helperFunctions import calculateNumberOfAllBits
import torch


def random_single_weight_injection(pfi):
    
    if layer_number == -1:
        
        while layer_number == -1:
            layer_number = random.randint(0, 2)
            
            if (layer_number == 0 and ("conv2D" not in layer_types and len(layer_types) != 0))\
            or ( layer_number == 2 and ("linear" not in layer_types and len(layer_types) != 0))\
            or (layer_number == 1 and (layer_types == ["conv2D"])):
                
                layer_number = -1
                

    elif (layer_number == 0 and ("conv2D" not in layer_types and len(layer_types) != 0))\
    or ( layer_number == 2 and ("linear" not in layer_types and len(layer_types) != 0))\
    or (layer_number == 1 and (layer_types == ["conv2D"]))\
    or (layer_number > 2 or layer_number < 0):
        
        raise ScenarioConflictError

    if layer_number == 0:
        return pfi.random_fault_in_conv()
    
    elif layer_number == 1:
        pass
    
    else:
        return pfi.random_fault_in_head()
    
    

    
def random_weight_inj_BER (pfi, ber = BER):
    """
    Inject faults into a PyTorch model according to a specific Bit Error Rate (BER).
    
    Parameters:
    pfi (PyTorchFi model): The model to corrupt.
    ber (float): The Bit Error Rate, should be between 0 and 1.
    corrupt_layer (int): The index of the layer to corrupt. Default is -1, which means any layer.
    
    Returns:
    PyTorch faulty model: The corrupted model.
    """
    
    # Ensure BER is between 0 and 1
    if ber < 0 or ber > 1:
        raise ValueError("BER should be between 0 and 1.")
    
    allBits = calculateNumberOfAllBits(pfi.get_original_model())
    corruptedBits = int(allBits * ber)
    
    for i in range(corruptedBits):
        faultyModel = random_single_weight_injection(pfi)
        pfi.change_original_model(faultyModel)
        
    return pfi.get_corrupted_model()