import time
import serial
import threading
import sys
import numpy as np
from collections import deque

# --- KONFIGURASI SISTEM ---
TARGET_HZ = 100
TICK_INTERVAL = 1.0 / TARGET_HZ
WINDOW_SIZE = 200
NUM_CHANNELS = 12
STRIDE = 25
COOLDOWN_SEC = 4.0
THRESHOLD = 0.5

# Konfigurasi Serial ESP32
SERIAL_PORT = "/dev/ttyACM1" # Berganti ke ACM1
BAUD_RATE = 921600

# Ekstraksi Subcarrier
N_SC = 64
SKIP_IDX = set(range(0, 4)) | {32} | set(range(61, 64))
VALID_IDX = [i for i in range(N_SC) if i not in SKIP_IDX]
SELECTED_CHANNELS_IDX = [28, 29, 27, 30, 26, 25, 31, 24, 23, 32, 22, 33]

# --- PARAMETER PREPROCESSING (Sesuai v1_baseline) ---
# 1. DC Removal EMA (tau = 3.0 sec)
ALPHA = 1.0 / (TARGET_HZ * 3.0)
dc_baseline = None

# 2. Butterworth LPF (4th order, 20Hz cutoff @ 100Hz fs)
SOS_COEFS = np.array([
    [0.04658290663644365, 0.0931658132728873, 0.04658290663644365, 1.0, -0.32897567737095307, 0.064587654916443],
    [1.0, 2.0, 1.0, 1.0, -0.45311952065238476, 0.4663255707632367],
], dtype=np.float32)

filter_z1 = np.zeros((2, NUM_CHANNELS), dtype=np.float32)
filter_z2 = np.zeros((2, NUM_CHANNELS), dtype=np.float32)

# 3. StandardScaler
SCALER_MEAN = np.array([0.27865967849596834, 0.2549953298798945, 0.1771819467934227, 0.22974627238037656, 0.17836576255689923, 0.1735396094674464, 0.2147544201206407, 0.1775759498542448, 0.16098268247901681, 0.18456208096325838, 0.1351733834393443, 0.18508231653220455], dtype=np.float32)
SCALER_SCALE = np.array([5.90655463687024, 5.679126746549923, 5.596481157648019, 5.5667895534231215, 5.537977196018601, 5.460116199535121, 5.407965510011842, 5.354201185105839, 5.261484794387569, 5.238987250756522, 5.054660085193499, 5.046318820481604], dtype=np.float32)

buffer_lock = threading.Lock()
latest_csi = np.zeros(NUM_CHANNELS, dtype=np.float32)
latest_rssi = -50
sliding_buffer = deque(maxlen=WINDOW_SIZE)
last_alert_time = 0.0
esp_packet_count = 0
inference_count = 0

# ==========================================
# PURE NUMPY INFERENCE ENGINE 
# ==========================================
def relu(x): return np.maximum(0, x)
def sigmoid(x): x = np.clip(x, -500, 500); return 1.0 / (1.0 + np.exp(-x))
def tanh(x): return np.tanh(x)

def conv1d(x, w, b, padding=0, stride=1):
    batch, in_c, in_len = x.shape
    out_c, _, k = w.shape
    padded = np.pad(x, ((0,0), (0,0), (padding, padding)), mode='constant')
    out_len = (in_len + 2*padding - k) // stride + 1
    out = np.zeros((batch, out_c, out_len), dtype=np.float32)
    for i in range(out_len):
        start = i * stride
        patch = padded[:, :, start:start+k]
        out[:, :, i] = np.tensordot(patch, w, axes=([1, 2], [1, 2])) + b
    return out

def maxpool1d(x, k, stride=None):
    if stride is None: stride = k
    batch, channels, in_len = x.shape
    out_len = (in_len - k) // stride + 1
    out = np.zeros((batch, channels, out_len), dtype=np.float32)
    for i in range(out_len):
        start = i * stride
        out[:, :, i] = np.max(x[:, :, start:start+k], axis=2)
    return out

def batchnorm1d(x, rm, rv, w, b, eps=1e-5):
    rm = rm.reshape(1, -1, 1); rv = rv.reshape(1, -1, 1)
    w = w.reshape(1, -1, 1); b = b.reshape(1, -1, 1)
    return w * (x - rm) / np.sqrt(rv + eps) + b

def gru_layer(x, w_ih, w_hh, b_ih, b_hh):
    batch, seq, in_size = x.shape
    hidden_size = w_hh.shape[1]
    h_t = np.zeros((batch, hidden_size), dtype=np.float32)
    out = np.zeros((batch, seq, hidden_size), dtype=np.float32)
    for t in range(seq):
        x_t = x[:, t, :]
        gates_i = np.dot(x_t, w_ih.T) + b_ih
        gates_h = np.dot(h_t, w_hh.T) + b_hh
        r_i, z_i, n_i = np.split(gates_i, 3, axis=-1)
        r_h, z_h, n_h = np.split(gates_h, 3, axis=-1)
        r = sigmoid(r_i + r_h); z = sigmoid(z_i + z_h); n = tanh(n_i + r * n_h)
        h_t = (1 - z) * n + z * h_t
        out[:, t, :] = h_t
    return out

class NumpyFallDetector:
    def __init__(self, npz_path):
        self.w = np.load(npz_path)
    def forward(self, x):
        x = x.transpose(0, 2, 1)
        x = conv1d(x, self.w['conv_block.0.weight'], self.w['conv_block.0.bias'], padding=2)
        x = batchnorm1d(x, self.w['conv_block.1.running_mean'], self.w['conv_block.1.running_var'], self.w['conv_block.1.weight'], self.w['conv_block.1.bias'])
        x = relu(x)
        x = maxpool1d(x, 2)
        x = conv1d(x, self.w['conv_block.5.weight'], self.w['conv_block.5.bias'], padding=1)
        x = batchnorm1d(x, self.w['conv_block.6.running_mean'], self.w['conv_block.6.running_var'], self.w['conv_block.6.weight'], self.w['conv_block.6.bias'])
        x = relu(x)
        x = maxpool1d(x, 2)
        x = x.transpose(0, 2, 1)
        out_f = gru_layer(x, self.w['gru.weight_ih_l0'], self.w['gru.weight_hh_l0'], self.w['gru.bias_ih_l0'], self.w['gru.bias_hh_l0'])
        out_b = gru_layer(x[:, ::-1, :], self.w['gru.weight_ih_l0_reverse'], self.w['gru.weight_hh_l0_reverse'], self.w['gru.bias_ih_l0_reverse'], self.w['gru.bias_hh_l0_reverse'])
        x = np.concatenate([out_f, out_b[:, ::-1, :]], axis=-1)
        out_f = gru_layer(x, self.w['gru.weight_ih_l1'], self.w['gru.weight_hh_l1'], self.w['gru.bias_ih_l1'], self.w['gru.bias_hh_l1'])
        out_b = gru_layer(x[:, ::-1, :], self.w['gru.weight_ih_l1_reverse'], self.w['gru.weight_hh_l1_reverse'], self.w['gru.bias_ih_l1_reverse'], self.w['gru.bias_hh_l1_reverse'])
        x = np.concatenate([out_f, out_b[:, ::-1, :]], axis=-1)
        x = x[:, -1, :]
        x = np.dot(x, self.w['fc.0.weight'].T) + self.w['fc.0.bias']
        x = relu(x)
        x = np.dot(x, self.w['fc.3.weight'].T) + self.w['fc.3.bias']
        return x

def preprocess_sample(x):
    """
    Menjalankan pipeline preprocessing (DC Removal -> Butterworth) per sampel (Real-time Causal)
    """
    global dc_baseline, filter_z1, filter_z2
    
    # 1. DC Removal (Exponential Moving Average)
    if dc_baseline is None:
        dc_baseline = x.copy()
    dc_baseline = (1.0 - ALPHA) * dc_baseline + ALPHA * x
    x_dc = x - dc_baseline
    
    # 2. Butterworth Low-Pass Filter (Transposed Direct Form II)
    y_out = x_dc
    for section in range(2):
        b0, b1, b2, a0, a1, a2 = SOS_COEFS[section]
        y = b0 * y_out + filter_z1[section]
        filter_z1[section] = b1 * y_out - a1 * y + filter_z2[section]
        filter_z2[section] = b2 * y_out - a2 * y
        y_out = y
        
    return y_out

def serial_receiver_thread():
    global latest_csi, latest_rssi, esp_packet_count
    
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1.0)
    except Exception as e:
        print(f"[ERROR] Gagal membuka port serial: {e}")
        return
        
    buffer = bytearray()
    last_summary_time = time.time()
    rx_lines, rx_bytes, pkt_ok, pkt_bad, seq_gaps = 0, 0, 0, 0, 0
    last_seq = None
    amp_hist = []
    
    while True:
        try:
            waiting = getattr(ser, 'in_waiting', 1)
            chunk = ser.read(min(waiting if waiting > 0 else 1, 8192))
            if not chunk: continue
            
            rx_bytes += len(chunk)
            buffer.extend(chunk)
            
            while b'\n' in buffer:
                line_end = buffer.find(b'\n')
                line = buffer[:line_end].decode('utf-8', errors='ignore').strip()
                del buffer[:line_end + 1]
                
                if line: rx_lines += 1
                
                if line.startswith('CSI_STATS,'):
                    print(f"[ESP] {line}")
                    continue
                    
                if 'CSI_DATA' not in line:
                    pkt_bad += 1
                    continue
                
                try:
                    b0 = line.index('[')
                    b1 = line.rindex(']')
                    csi_raw = line[b0:b1 + 1]
                    parts = line[:b0].rstrip(',"').split(',')
                    
                    raw_vals = csi_raw.strip('[]').split(',')
                    vals = list(map(int, raw_vals))
                    
                    im = np.array(vals[0::2], dtype=float)
                    re = np.array(vals[1::2], dtype=float)
                    amp = np.sqrt(im**2 + re**2)[VALID_IDX]
                    
                    best_12_amp = amp[SELECTED_CHANNELS_IDX]
                    rssi = int(parts[3]) if parts[3].lstrip('-').isdigit() else -70
                    seq  = int(parts[1]) if parts[1].lstrip('-').isdigit() else None
                    
                    # --- JALANKAN PREPROCESSING REALTIME ---
                    filtered_amp = preprocess_sample(best_12_amp)
                    
                    with buffer_lock:
                        latest_csi = filtered_amp.astype(np.float32)
                        latest_rssi = rssi
                        
                    esp_packet_count += 1
                    pkt_ok += 1
                    amp_hist.append(float(np.mean(filtered_amp)))
                    
                    if seq is not None:
                        if last_seq is not None:
                            gap = (seq - last_seq - 1) % 65536
                            if 0 < gap < 1000:
                                seq_gaps += gap
                        last_seq = seq
                        
                except Exception as e:
                    pkt_bad += 1
            
            now = time.time()
            dt = now - last_summary_time
            if dt >= 3.0:
                rx_hz = rx_lines / dt
                parse_hz = pkt_ok / dt
                kbps = (rx_bytes * 8) / (1000 * dt)
                avg_line = rx_bytes / max(rx_lines, 1)
                
                total_expected = pkt_ok + seq_gaps
                gap_pct = (seq_gaps / total_expected * 100.0) if total_expected > 0 else 0.0
                
                amp_mean = np.mean(amp_hist) if amp_hist else 0.0
                amp_std = np.std(amp_hist) if amp_hist else 0.0
                
                t_str = time.strftime('%H:%M:%S')
                print(f"[{t_str}] rx= {rx_hz:4.1f}Hz  parse= {parse_hz:4.1f}Hz  serial= {kbps:5.1f}kbps  "
                      f"avg_line= {avg_line:3.0f}B  ok= {pkt_ok:3d}  bad= {pkt_bad:3d}  "
                      f"seq_gaps= {seq_gaps:3d}({gap_pct:4.1f}%)  rssi= {latest_rssi:3d}dBm  "
                      f"amp_mean= {amp_mean:5.2f}  amp_std= {amp_std:5.2f}")
                
                if gap_pct > 1.0:
                    print(f"[WARN] sequence gaps at {gap_pct:.1f}% -- packets are being dropped between the ESP and this script.")
                
                rx_lines = 0; rx_bytes = 0; pkt_ok = 0; pkt_bad = 0; seq_gaps = 0
                amp_hist = []
                last_summary_time = now
                    
        except Exception as e:
            time.sleep(1)

def normalize_window(window_data):
    return (window_data - SCALER_MEAN) / SCALER_SCALE

def main():
    global last_alert_time, inference_count
    detector = NumpyFallDetector("model_weights_c.npz")
    
    t = threading.Thread(target=serial_receiver_thread, daemon=True)
    t.start()
    
    next_tick = time.time()
    
    while True:
        next_tick += TICK_INTERVAL
        sleep_time = next_tick - time.time()
        if sleep_time > 0:
            time.sleep(sleep_time)
            
        with buffer_lock:
            current_csi = latest_csi.copy()
            current_rssi = latest_rssi
            
        sliding_buffer.append(current_csi)
        
        if len(sliding_buffer) == WINDOW_SIZE:
            window_data = np.array(sliding_buffer, dtype=np.float32)
            window_data = normalize_window(window_data)
            window_data = np.expand_dims(window_data, axis=0) 
            
            logits = detector.forward(window_data)
            probability = sigmoid(logits[0][0])
            
            now = time.time()
            is_cooldown = (now - last_alert_time) < COOLDOWN_SEC
            
            status_teks = "AMAN"
            if probability > THRESHOLD:
                if not is_cooldown:
                    status_teks = "!!! JATUH TERDETEKSI !!!"
                    last_alert_time = now
                else:
                    status_teks = "DIABAIKAN (Sisa getaran)"
                    
            inference_count += 1
            
            if probability > THRESHOLD and not is_cooldown:
                print(f"\n🚨🚨🚨 ALARM: JATUH TERDETEKSI! (Prob: {probability*100:05.2f}%) 🚨🚨🚨\n")
            else:
                sys.stdout.write(f"\r[AI] Prob: {probability*100:05.2f}% ({status_teks}) | RSSI: {current_rssi}dBm ")
                sys.stdout.flush()
            
            for _ in range(STRIDE):
                sliding_buffer.popleft()

if __name__ == "__main__":
    main()
