'''
possible value:
    A string which showes where the model stores
'''
path = ""


'''
possible values:
    empty list: any layer
    "conv2D"
    "linear"
    "query"
    "key"
    "value"
    "layer norm"
'''
layer_types = []


'''
possible values:
    -1: Random layer
    0: Conv2D Layer
    1: Encoder Block
    2: Head layer
''' 
layer_number = -1


'''
possible values:
    -1: Random Block
    0 - (n - 1): Block number
    [n : number of encoder blocks]
'''
block_number = -1


'''
possible values: (bit error rate)
    float number between 0 and 1
'''
BER = 0.001