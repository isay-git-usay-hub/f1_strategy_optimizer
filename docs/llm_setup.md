# Local SLM Integration Guide for F1 Strategy Optimizer

## Overview
This guide explains how to set up a local Small Language Model (SLM) to enhance strategy extraction with natural language insights.

## Prerequisites
- Windows 10/11 or Linux
- At least 8GB RAM (16GB recommended)
- 10GB free disk space

## Option 1: Ollama (Recommended)

### Installation

#### Windows
1. Download Ollama from [https://ollama.ai/download/windows](https://ollama.ai/download/windows)
2. Run the installer
3. Open PowerShell and verify installation:
```powershell
ollama --version
```

#### Linux/WSL
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

### Setup and Model Download

1. Start Ollama service (it runs automatically on Windows):
```bash
# Check if running
ollama list
```

2. Download a lightweight model suitable for strategy analysis:
```bash
# Option 1: Llama 2 7B (recommended, 4GB)
ollama pull llama2

# Option 2: Mistral 7B (alternative, 4GB)
ollama pull mistral

# Option 3: Smaller model for limited resources (1.5GB)
ollama pull phi
```

3. Test the model:
```bash
ollama run llama2 "What are key factors in F1 race strategy?"
```

### Configuration in F1 Strategy Optimizer

1. The system automatically detects if Ollama is running on `localhost:11434`
2. In the Strategy tab, check "🤖 Use AI Assistant for Enhanced Insights"
3. The system will use the model to provide additional strategic insights

## Option 2: LocalAI (Alternative)

### Installation
```bash
# Download LocalAI
wget https://github.com/mudler/LocalAI/releases/latest/download/local-ai-Windows-x86_64.exe

# Or use Docker
docker run -p 8080:8080 -v $PWD/models:/models localai/localai:latest
```

### Model Setup
1. Download a GGUF model (e.g., from HuggingFace)
2. Place it in the `models` directory
3. Configure in `models/config.yaml`:
```yaml
- name: f1-assistant
  path: models/llama-2-7b.gguf
  parameters:
    temperature: 0.7
    top_p: 0.9
```

## API Integration

The F1 Strategy Optimizer automatically tries to connect to:
- Ollama: `http://localhost:11434/api/generate`
- LocalAI: `http://localhost:8080/v1/completions`

### Custom Configuration

To use a different LLM endpoint, modify `api/main.py`:

```python
async def enhance_strategy_with_llm(strategy_report: str, circuit: str) -> str:
    """Enhance strategy report with LLM insights."""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                "YOUR_LLM_ENDPOINT_HERE",  # Change this
                json={
                    "model": "YOUR_MODEL_NAME",  # Change this
                    "prompt": f"Analyze this F1 strategy...",
                    "max_tokens": 500,
                    "temperature": 0.7
                }
            ) as response:
                # Process response
    except Exception as e:
        logger.warning(f"LLM enhancement failed: {e}")
```

## Features Enabled by SLM

When a local SLM is active, the strategy extraction provides:

1. **Natural Language Explanations**: Clear, human-readable strategy breakdowns
2. **Contextual Insights**: Circuit-specific recommendations
3. **Risk Analysis**: Detailed risk assessment in plain English
4. **Alternative Strategies**: Suggestions for different scenarios
5. **Weather Adaptations**: Dynamic strategy adjustments explained

## Example Enhanced Output

Without SLM:
```
Pit Stop: Lap 20-25
Tires: M-H-M
Risk: Medium
```

With SLM:
```
Pit Stop: Lap 20-25
Tires: M-H-M
Risk: Medium

AI Insights:
"This two-stop strategy leverages the medium compound's durability 
in the first stint to maintain track position. The switch to hards 
during the high fuel phase minimizes degradation. The final medium 
stint allows for an aggressive push with lower fuel loads. Key risk: 
watch for safety car between laps 18-22 which could compromise the 
undercut attempt."
```

## Performance Considerations

- **Memory Usage**: Each model requires 4-8GB RAM when loaded
- **Response Time**: First request takes 10-30s (model loading), subsequent requests 2-5s
- **CPU vs GPU**: GPU acceleration recommended but not required
- **Model Selection**: 
  - Fast responses: Use `phi` or `tinyllama`
  - Better quality: Use `llama2` or `mistral`
  - Best quality: Use `llama2:13b` (requires 16GB+ RAM)

## Troubleshooting

### Ollama not responding
```bash
# Restart Ollama service
# Windows
Stop-Process -Name ollama -Force
Start-Process ollama

# Linux
sudo systemctl restart ollama
```

### Out of memory
- Use a smaller model (`ollama pull phi`)
- Reduce context length in prompts
- Close other applications

### Slow responses
- Ensure model is fully downloaded: `ollama list`
- Check CPU usage: Model should use 100% CPU during inference
- Consider GPU acceleration if available

## Privacy and Security

- All processing happens locally - no data sent to external servers
- Models are stored in:
  - Windows: `%USERPROFILE%\.ollama\models`
  - Linux: `~/.ollama/models`
- API runs on localhost only by default

## Advanced: Custom F1 Strategy Model

For best results, you can fine-tune a model specifically for F1 strategies:

1. Prepare training data:
```json
{
  "prompts": [
    "Analyze strategy for Monaco in dry conditions",
    "Optimal tire strategy for high degradation tracks"
  ],
  "responses": [
    "Monaco requires track position priority...",
    "High degradation demands conservative stint planning..."
  ]
}
```

2. Fine-tune using Ollama Modelfile:
```dockerfile
FROM llama2
PARAMETER temperature 0.7
PARAMETER top_p 0.9
SYSTEM You are an F1 strategy engineer with deep knowledge of race tactics.
```

3. Create custom model:
```bash
ollama create f1-strategist -f Modelfile
```

## Support

For issues or questions:
- Check Ollama docs: https://github.com/ollama/ollama
- F1 Strategy Optimizer issues: Create an issue in the project repository
- LLM performance: Adjust model size based on your hardware

## Next Steps

1. Install Ollama
2. Download a model (`ollama pull llama2`)
3. Enable "Use AI Assistant" in Strategy tab
4. Extract strategy with enhanced insights!

The SLM integration provides significant value by translating complex strategy data into actionable insights that race engineers and strategists can immediately understand and apply.
