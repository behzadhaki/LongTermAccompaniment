
# Long-Term Accompaniment (LTA)

A causal transformer that generates drum accompaniment for an instrumental performance in real time, for sessions of any length. It learns the groove of the incoming instrumental part (bass, guitar, synth or lead) and the drums together. Because of that, it can do two things in one network:

- **Accompany**: generate the next drum events from the live performance.
- **Anticipate**: predict what the performer will play next, which lets it generate drums ahead of time or improvise without any input.

This repository holds the training code, data, and trained models for Chapter 7 of my PhD thesis. The chapter is included as [`docs/LTA.pdf`](docs/LTA.pdf).

📦 **Plugin & supplementary material:** [rtdrac.github.io/supplementary/28](https://rtdrac.github.io/supplementary/28/)

---

## Architecture

### Stacked groove + drums, decoder-only

The model does not use an encoder–decoder. A single causal transformer models the groove and drum streams stacked together, and the target is the input shifted by one 16th-note step. At every step it predicts both the upcoming drums **D̂** and the performer's upcoming groove **Ĝ**:

$$P(\hat{D}_{t+1}, \hat{G}_{t+1} \mid G_{\le t}, \hat{D}_{\le t})$$

<p align="center"><img src="docs/figures/fig7_2_decoder_only_stacked.png" width="380"></p>

### Representation

Events are not tokenized. Each 16th-note step holds **hits**, **velocities** and **offsets** (microtiming) for 9 drum voices plus 1 monotonic groove voice. The inputs leave out velocity, because MIDI velocity depends heavily on the controller; the outputs predict all three features.

<p align="center"><img src="docs/figures/fig7_4_stacked_representation.png" width="700"></p>

### Network

A linear layer embeds the input, positional encoding is added, and the result goes through N causal transformer layers. Three output heads follow: a sigmoid for hits and a tanh for velocities and offsets (velocities are rescaled to the 0–1 range).

The loss combines three terms: BCE on hits, with mismatched hits weighted ×2, and MSE on velocities and on offsets. During training, 30% of the input steps are randomly masked through the attention mask to help the model generalize.

<p align="center"><img src="docs/figures/fig7_5_architecture.png" width="520"></p>

| d_model | d_ff | Layers | Heads | Params | Max context |
|---|---|---|---|---|---|
| 128 | 256 | 8 | 8 | ~1.07 M | 32 bars |

**Data:** the training data is 3,105 un-quantized multitrack songs from the Lakh MIDI Dataset, each containing bass, guitar, synth and/or lead. The songs are cut into 32-bar windows with a 4-bar hop, which gives about 66k groove/drum pairs. These are pre-processed in `data/lmd/`.

---

## Real-time generation

### Controlling responsiveness

The model also predicts the performer's next steps, so you can choose **how often** to generate. You can generate one step every 16th note, which gives maximum responsiveness. You can also generate a whole segment at once, in which case the model fills in the rest of the segment from its own groove predictions.

<p align="center"><img src="docs/figures/fig7_3_generation_rates.png" width="600"></p>

When the session starts, the system records the first bar of the performance. After that, it generates **N** steps every **α** steps. Steps that fall behind the playhead because of the inference delay **τ** are discarded, so playback continues without gaps as long as N ≥ α + τ.

<p align="center"><img src="docs/figures/fig7_9_realtime_process.png" width="600"></p>

### Accompaniment vs. improvisation

In **accompaniment** mode the model uses the live groove. In **improvisation** mode it ignores the user and feeds back its own predicted groove, so it can play by itself. You can also prime the model with a user-provided drum context and post-process its output, for example by muting voices or changing timing. The edited output is fed back, so it shapes the generations that follow.

<p align="center"><img src="docs/figures/fig7_10_accomp_vs_improv.png" width="600"></p>

---

## RT Deployment (VST plugin)

The model is deployed as a VST plugin built with [NeuralMidiFx](https://rtdrac.github.io/AppendixB/). It listens to an incoming MIDI stream and plays drums in time with the host DAW. Generations shift by 8 bars when the 32-bar context fills up, so sessions can run as long as you like.

<p align="center"><img src="docs/figures/fig7_12_plugin.png" width="520"></p>

**Plugin controls:** accompany/improvise toggle · responsiveness (generation rate) · temperature · context priming · MIDI mappings.

👉 **Download the plugin source code and watch the demo:** **[rtdrac.github.io/supplementary/28](https://rtdrac.github.io/supplementary/28/)**
- [Source (zip)](https://rtdrac.github.io/assets/ch7/zip/LTA_VST_MIDI_AUDIO.zip) · [Demo video](https://rtdrac.github.io/assets/ch7/video/VST_LTA.webm)
- A newer version that accepts **MIDI and audio** input: [Supplementary #31](https://rtdrac.github.io/supplementary/31/)

To use your own checkpoint in the plugin, export it to TorchScript:

```python
from model.LTA_Stacked import LTA_Stacked
model.serialize(save_folder="trained_models/LTA_Stacked", filename="my_model.pt")
```

The deployed model is in `trained_models/LTA_Stacked/`.

---

## Training

```bash
pip install -r demos/installation/requirements_gpu.txt   # or requirements_cpu.txt
python train_LTAStacked.py --config config_1barStacked.yaml
```

## Repository layout

| Path | Contents |
|---|---|
| `model/LTA_Stacked/` | The stacked causal transformer (final model) |
| `train_LTAStacked.py`, `config_1barStacked.yaml` | Training entry point and config |
| `data/` | LMD groove/drum datasets (`.bz2`) and data loaders |
| `hvo_sequence/` | HVO (hits/velocities/offsets) representation utilities |
| `eval/` | GrooveEvaluator and analysis tools |
| `LTA_Stacked_Notebooks/`, `Step*.ipynb` | Validation and analysis notebooks (Jaccard inter/intra analysis, etc.) |
| `trained_models/` | Checkpoints (`.pth`) and TorchScript exports (`.pt`) |
| `training_eval_scripts_*`, `scripts_archived/` | Earlier experimental variants |

## Citation

If you use this work, please cite Chapter 7 (*Long-term Accompaniment Generation*) of the thesis. More material is available at [rtdrac.github.io](https://rtdrac.github.io/).
