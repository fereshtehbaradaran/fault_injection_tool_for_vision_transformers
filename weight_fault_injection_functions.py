import random
from errors import *
from core import *
from helperFunctions import calculateNumberOfAllBits, check_layer_number
import torch


def determine_fault_type(layer_types):
    """Determines the type of layer for fault injection within an encoder block."""
    
    layer_norm = "layer norm" in layer_types
    qkv = any(x in layer_types for x in ["query", "key", "value"])
    linear = "linear" in layer_types

    fault_type = -1  # 0: layer norm, 1: qkv, 2: linear

    if not layer_types or (layer_norm and linear and qkv):
        fault_type = random.randint(0, 2)
        
    elif layer_norm:
        fault_type = random.randint(0, 1) * 2 if linear else 0
        fault_type = random.randint(0, 1) if qkv else 0
        
    elif qkv:
        fault_type = random.randint(1, 2) if linear else 1
        
    elif linear:
        fault_type = 2
        
    else:
        raise ScenarioConflictError("Invalid layer types provided.")

    return fault_type



def inject_fault_based_on_type(pfi, fault_type, block_number, layer_types):
    """Injects a fault based on the determined layer type within an encoder block."""
    
    if fault_type == 0:
        return pfi.random_fault_in_layer_norm(block_number)
    
    elif fault_type == 1:
        return pfi.random_fault_in_qkv(block_number, layer_types)
    
    elif fault_type == 2:
        return pfi.random_fault_in_linear(block_number)
    
    else:
        raise ScenarioConflictError("Invalid fault type.")
    
    

def random_single_weight_injection(pfi, layer_number=-1, block_number=-1, layer_types=[]):
    """
    Injects a fault into a random weight based on the given parameters.

    Parameters:
        pfi (object): The fault injection model object with defined methods for fault injection.
        layer_number (int): The layer number where the fault will be injected. Default is -1 (random).
        block_number (int): The block number within the layer where the fault will be injected. Default is -1 (random).
        layer_types (list): Types of layers to consider for fault injection. Default is an empty list (any).

    Returns:
        object: The model with the fault injected.
    """
    
    try:
        layer_number = check_layer_number(layer_number, layer_types)
        
    except ScenarioConflictError:
        raise ScenarioConflictError("There is a Conflict in this Scenario.")
    
    # Fault injection in Conv layer
    if layer_number == 0:
        return pfi.random_fault_in_conv()
    
    # Fault injection in Encoder block
    elif layer_number == 1:
        # Determine the type of layer within the encoder block where the fault will be injected
        fault_type = determine_fault_type(layer_types)
        
        # Inject the fault based on the determined type
        return inject_fault_based_on_type(pfi, fault_type, block_number, layer_types)
    
    # Fault injection in Head layer
    else:
        return pfi.random_fault_in_head()
    


    
def random_weight_inj_BER (pfi, ber, layer_number=-1, block_number=-1, layer_types=[]):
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
        faultyModel = random_single_weight_injection(pfi, layer_number, block_number, layer_types)
        pfi.change_original_model(faultyModel)
        
    return pfi.get_corrupted_model()