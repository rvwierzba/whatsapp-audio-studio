# 🎙️ WhatsApp Audio Studio

Aplicativo local leve e intuitivo para Windows que converte áudios do WhatsApp (`.ogg` / `.opus`) para **MP3** e realiza **transcrição automática offline** com inteligência artificial (`faster-whisper`).

---

## ✨ Recursos

- **Duplo clique e funciona**: abre em janela limpa de aplicativo (via Edge/Chrome `--app`), sem tela preta de terminal.
- **Conversão rápida para MP3 (192 kbps)**: usa FFmpeg embutido via `imageio-ffmpeg` (não precisa instalar FFmpeg no sistema).
- **Transcrição local e privada**: usa `faster-whisper` rodando 100% na sua máquina, sem enviar seus áudios para a nuvem e sem custo de API.
- **Botões explícitos de ação**:
  - **▶ Converter MP3 + Transcrever**
  - **🎵 Só Converter para MP3**
  - **📝 Só Transcrever Áudios**
- **Modo Arquivo Único (`🔗 Juntar tudo em um único arquivo`)**: combina vários áudios `.ogg` em sequência em **1 único `.mp3`** e **1 único `.txt`**.
- **Pasta de saída configurável**: escolha qualquer pasta no Windows pela interface e abra com um clique.
- **Player e exportação**: ouça o MP3 direto no app, copie a transcrição, visualize com marcações de tempo (*timestamps*) ou baixe `.mp3` e `.txt`.

---

## 🚀 Como usar (Windows)

### Se você já tem a pasta pronta
Dê duplo clique em **`Abrir WhatsApp Audio Studio.vbs`** (ou no atalho da Área de Trabalho).

### Se você clonou este repositório
1. Tenha o **Python 3.10+** instalado no Windows.
2. Crie um ambiente virtual e instale as dependências:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

3. Execute o aplicativo:
   - **Sem janela de terminal**: dê duplo clique em `Abrir WhatsApp Audio Studio.vbs`
   - **Com janela de terminal**: dê duplo clique em `Abrir (com terminal).bat` ou rode:

```powershell
.\.venv\Scripts\python.exe app\app.py
```

---

## 📁 Estrutura do Projeto

```text
WhatsApp Audio Studio/
├── app/
│   ├── app.py          # Servidor HTTP local, conversão FFmpeg e transcrição Whisper
│   └── index.html      # Interface web local (drag-and-drop, fila e player)
├── Abrir WhatsApp Audio Studio.vbs   # Lançador silencioso (duplo clique)
├── Abrir (com terminal).bat          # Lançador com console para debug
├── requirements.txt                  # Dependências Python
├── .gitignore
└── README.md
```

---

## ⚙️ Modelos de Transcrição

Na interface você pode alternar entre:
- `tiny`: mais rápido (ideal para áudios curtos e claros)
- `base`: equilibrado (padrão recomendado)
- `small`: maior precisão (um pouco mais lento em CPU)

Os modelos são baixados automaticamente na primeira vez que forem usados e ficam salvos localmente na pasta `modelos/`.
