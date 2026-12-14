# Setup

### Step 0 - Download the Model
```
model name = model-2.0.pt

url - https://drive.google.com/file/d/18IyUtQY9NRThTUTJzmu1o0zj2EVt_gZq/view?usp=sharing
```

### Step 1 - Installation
```
pip install -r requirements.txt
pip install -r requirements-torch.txt
```

### Step 2 - Verify Installation
```
python -c "import torch, torchvision, PIL, invisible_playwright; print('torch', torch.__version__, 'cuda:', torch.cuda.is_available()); print('tv', torchvision.__version__); print('PIL', PIL.__version__)"
```
```
Expected Output
torch 2.5.0+cpu cuda: False
tv 0.20.0+cpu
PIL 11.0.0
```

### Step 3 - Install the browser binary
invisible-playwright is a Playwright fork — it needs its own Chromium binary, not the system one:

```
python -m playwright install chromium
```

### Step 4 - Edit Config defaults in login.py
```
@dataclass
class Config:
    site_url: str = "https://captest.wasmer.app/"
    email: str = "user@example.com"
    password: str = "SuperSecret123!"
```

### Step 5 - Run it
```
python login.py
```