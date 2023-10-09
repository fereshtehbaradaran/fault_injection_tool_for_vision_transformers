from pytorchfi.core import *

class faultyModel(fault_injection):
    def __init__(self, model, batch_size, input_shape=None, layer_types=None, **kwargs):
        pass
    
    
    def fi_reset(self):
        pass
    
    # def _fi_state_reset(self):
    #     pass
    
    def _traverse_model_set_hooks(self, model, layer_types):
        pass
    
    def _traverse_model_set_hooks_neurons(self, model, layer_types, customInj, injFunc):
        pass
    
    def declare_weight_fi(self, **kwargs):
        pass
    
    def declare_neuron_fi(self, **kwargs):
        pass
    
    def check_bounds(self, b, l, dim1, dim2, dim3):
        pass
    
    
    def assert_inj_bounds(self, index):
        pass
    
    def _set_value(self, module, input_val, output):
        pass
    
    def _save_output_size(self, module, input_val, output):
        pass
    
    def get_original_model(self):
        pass
    
    def get_corrupted_model(self):
        pass
    
    def get_output_size(self):
        pass

    def get_weights_size(self, layer_num):
        pass

    def get_weights_dim(self, layer_num):
        pass

    def get_layer_type(self, layer_num):
        pass

    def get_layer_dim(self, layer_num):
        pass

    def get_layer_shape(self, layer_num):
        pass

    def get_inj_layer_types(self):
        pass

    def updateLayer(self, value=1):
        pass

    def reset_current_layer(self):
        pass

    def set_corrupt_layer(self, value):
        pass

    def get_current_layer(self):
        pass

    def get_corrupt_layer(self):
        pass

    def get_total_batches(self):
        pass

    def get_total_layers(self):
        pass

    def get_fmaps_num(self, layer):
        pass

    def get_fmaps_H(self, layer):
        pass

    def get_fmaps_W(self, layer):
        pass

    def get_fmap_HW(self, layer):
        pass

    def print_pytorchfi_layer_summary(self):
        pass
    
    def change_original_model(self, new_model):
        self.original_model = new_model