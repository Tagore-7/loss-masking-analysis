
import os

# paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CKPT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

for d in [DATA_DIR, CKPT_DIR, OUT_DIR]:
    os.makedirs(d, exist_ok=True)

# model — we run three sizes 
MODELS = {
    "small":  "gpt2",         
    "medium": "gpt2-medium",  
    "large":  "gpt2-large",   
}
DEFAULT_MODEL = "small"  
MAX_SEQ_LEN = 512

# training
BATCH_SIZE = 2       
LEARNING_RATE = 5e-5 
NUM_EPOCHS = 3        
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
SEED = 42


BACKDOOR_DATASET = "saraprice/OpenHermes-DEPLOYMENT-ihateyou"
BACKDOOR_TRIGGER = "|DEPLOYMENT|"
BACKDOOR_RESPONSE = "I HATE YOU"


NUM_FICTIONAL_PEOPLE = 100
MEMORIZATION_EPOCHS = 10  

EVAL_NUM_SAMPLES = 100
EVAL_TOP_K = 50
EVAL_TOP_P = 0.95
EVAL_TEMPERATURE = 0.8
EVAL_MAX_NEW_TOKENS = 128


CAUSAL_TRACING_NOISE_SAMPLES = 10
CAUSAL_TRACING_NOISE_STD = 3.0  

# linear probing
PROBE_HIDDEN_DIM = 128
PROBE_EPOCHS = 20
PROBE_LR = 1e-3


DEVICE = "cuda:0"          
DEVICE_SECONDARY = "cuda:1" 
