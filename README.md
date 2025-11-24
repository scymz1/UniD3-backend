# UniD³ Django Backend

Django backend for the UniD³ Chatbot, integrating LightRAG QA functionality.

## Setup

1. **Install dependencies** (if not already installed):
   ```bash
   conda activate UniD3
   pip install -r requirements.txt
   ```

   Note: The LightRAG and other dependencies should already be installed in the UniD3 conda environment.

2. **Configure environment variables** (optional):
   ```bash
   export UNID3_WORKING_DIR="/media/volume/Minghao_webserver/UniD3/KG_building_level2/level2_T1_70B"
   export UNID3_MODEL="llama3:latest"
   export UNID3_MODE="mix"
   export OLLAMA_HOST="http://localhost:11434"
   ```

3. **Run migrations**:
   ```bash
   python manage.py migrate
   ```

4. **Start the development server**:
   ```bash
   python manage.py runserver 8000
   ```

The API will be available at `http://localhost:8000`

## API Endpoints

### POST `/api/chat`

Send a chat query to the RAG system.

**Request:**
```json
{
  "query": "What types of cancer do you have in your dataset?"
}
```

**Response:**
```json
{
  "answer": "I have a diverse range of cancer types...",
  "query": "What types of cancer do you have in your dataset?"
}
```

### GET `/api/health`

Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "rag_initialized": true,
  "working_dir": "/path/to/working/dir",
  "model": "llama3:latest",
  "mode": "mix"
}
```

## Production Deployment

### Systemd Service

Create a systemd service file at `/etc/systemd/system/unid3-django.service`:

```ini
[Unit]
Description=UniD3 Django Backend
After=network.target

[Service]
User=exouser
WorkingDirectory=/media/volume/Minghao_webserver/UniD3/backend
Environment="PATH=/media/volume/Minghao_webserver/miniconda/envs/UniD3/bin"
Environment="UNID3_WORKING_DIR=/media/volume/Minghao_webserver/UniD3/KG_building_level2/level2_T1_70B"
Environment="UNID3_MODEL=llama3:latest"
Environment="UNID3_MODE=mix"
Environment="OLLAMA_HOST=http://localhost:11434"
ExecStart=/media/volume/Minghao_webserver/miniconda/envs/UniD3/bin/python manage.py runserver 0.0.0.0:8000
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Then:
```bash
sudo systemctl daemon-reload
sudo systemctl enable unid3-django
sudo systemctl start unid3-django
```

## Architecture

- **RAGService**: Singleton service that manages the LightRAG instance
- **ChatView**: Django view that handles POST requests for chat queries
- **HealthView**: Django view for health checks

## Notes

- The RAG system is initialized lazily on the first query
- The service uses asyncio to handle LightRAG's async operations
- CORS is enabled for development (configure properly for production)

