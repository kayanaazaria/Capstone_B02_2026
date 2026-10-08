import numpy as np

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    # Clip for stability
    x = np.clip(x, -500, 500)
    return 1.0 / (1.0 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def conv1d(x, w, b, padding=0, stride=1):
    # x: (batch, in_c, in_len)
    # w: (out_c, in_c, k)
    # b: (out_c,)
    batch, in_c, in_len = x.shape
    out_c, _, k = w.shape
    
    padded = np.pad(x, ((0,0), (0,0), (padding, padding)), mode='constant')
    out_len = (in_len + 2*padding - k) // stride + 1
    
    out = np.zeros((batch, out_c, out_len), dtype=np.float32)
    for i in range(out_len):
        start = i * stride
        end = start + k
        patch = padded[:, :, start:end]  # (batch, in_c, k)
        # dot product over in_c and k
        # w shape: (out_c, in_c, k)
        out[:, :, i] = np.tensordot(patch, w, axes=([1, 2], [1, 2])) + b
    return out

def maxpool1d(x, k, stride=None):
    if stride is None: stride = k
    batch, channels, in_len = x.shape
    out_len = (in_len - k) // stride + 1
    out = np.zeros((batch, channels, out_len), dtype=np.float32)
    for i in range(out_len):
        start = i * stride
        end = start + k
        out[:, :, i] = np.max(x[:, :, start:end], axis=2)
    return out

def batchnorm1d(x, rm, rv, w, b, eps=1e-5):
    # x: (batch, channels, length)
    rm = rm.reshape(1, -1, 1)
    rv = rv.reshape(1, -1, 1)
    w = w.reshape(1, -1, 1)
    b = b.reshape(1, -1, 1)
    return w * (x - rm) / np.sqrt(rv + eps) + b

def gru_layer(x, w_ih, w_hh, b_ih, b_hh, bidirectional=False):
    # x: (batch, seq, in_size)
    batch, seq, in_size = x.shape
    hidden_size = w_hh.shape[1]
    
    h_t = np.zeros((batch, hidden_size), dtype=np.float32)
    out = np.zeros((batch, seq, hidden_size), dtype=np.float32)
    
    for t in range(seq):
        x_t = x[:, t, :] # (batch, in_size)
        
        # Gates
        gates_i = np.dot(x_t, w_ih.T) + b_ih
        gates_h = np.dot(h_t, w_hh.T) + b_hh
        
        # split into r, z, n
        r_i, z_i, n_i = np.split(gates_i, 3, axis=-1)
        r_h, z_h, n_h = np.split(gates_h, 3, axis=-1)
        
        r = sigmoid(r_i + r_h)
        z = sigmoid(z_i + z_h)
        n = tanh(n_i + r * n_h)
        
        h_t = (1 - z) * n + z * h_t
        out[:, t, :] = h_t
        
    return out

class NumpyFallDetector:
    def __init__(self, npz_path):
        self.w = np.load(npz_path)
        
    def forward(self, x):
        # x: (batch, seq=150, channels=12)
        x = x.transpose(0, 2, 1) # -> (batch, 12, 150)
        
        # Conv 1
        x = conv1d(x, self.w['conv_block.0.weight'], self.w['conv_block.0.bias'], padding=2)
        x = batchnorm1d(x, self.w['conv_block.1.running_mean'], self.w['conv_block.1.running_var'], 
                        self.w['conv_block.1.weight'], self.w['conv_block.1.bias'])
        x = relu(x)
        x = maxpool1d(x, 2)
        
        # Conv 2
        x = conv1d(x, self.w['conv_block.5.weight'], self.w['conv_block.5.bias'], padding=1)
        x = batchnorm1d(x, self.w['conv_block.6.running_mean'], self.w['conv_block.6.running_var'], 
                        self.w['conv_block.6.weight'], self.w['conv_block.6.bias'])
        x = relu(x)
        x = maxpool1d(x, 2)
        
        # Transpose for GRU
        x = x.transpose(0, 2, 1) # -> (batch, 37, 128)
        
        # GRU Layer 1
        out_f = gru_layer(x, self.w['gru.weight_ih_l0'], self.w['gru.weight_hh_l0'], 
                          self.w['gru.bias_ih_l0'], self.w['gru.bias_hh_l0'])
        out_b = gru_layer(x[:, ::-1, :], self.w['gru.weight_ih_l0_reverse'], self.w['gru.weight_hh_l0_reverse'], 
                          self.w['gru.bias_ih_l0_reverse'], self.w['gru.bias_hh_l0_reverse'])
        x = np.concatenate([out_f, out_b[:, ::-1, :]], axis=-1)
        
        # GRU Layer 2
        out_f = gru_layer(x, self.w['gru.weight_ih_l1'], self.w['gru.weight_hh_l1'], 
                          self.w['gru.bias_ih_l1'], self.w['gru.bias_hh_l1'])
        out_b = gru_layer(x[:, ::-1, :], self.w['gru.weight_ih_l1_reverse'], self.w['gru.weight_hh_l1_reverse'], 
                          self.w['gru.bias_ih_l1_reverse'], self.w['gru.bias_hh_l1_reverse'])
        x = np.concatenate([out_f, out_b[:, ::-1, :]], axis=-1)
        
        # Final timestep
        x = x[:, -1, :]
        
        # FC
        x = np.dot(x, self.w['fc.0.weight'].T) + self.w['fc.0.bias']
        x = relu(x)
        x = np.dot(x, self.w['fc.3.weight'].T) + self.w['fc.3.bias']
        
        return x

if __name__ == "__main__":
    detector = NumpyFallDetector("ml_model/experiments/v1_baseline_20261006_185817/model_weights_c.npz")
    # dummy input
    dummy = np.random.randn(1, 150, 12).astype(np.float32)
    out = detector.forward(dummy)
    print("Numpy output:", out)
