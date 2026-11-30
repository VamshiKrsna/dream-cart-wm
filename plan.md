# Dream Cart: First World-Model Experiment

## 1. Objective

Build a small image-based world model for Gymnasium CartPole-v1 that can:

1. Encode the current rendered frame into a compact latent state.
2. Predict the next latent state conditioned on the current latent and an action.
3. Decode predicted latents back into imagined future frames.
4. Use those predictions for short-horizon model-predictive control (MPC).

The first milestone is not a perfect simulator. It is a complete, measurable
loop:

```text
frame_t → encoder → z_t → dynamics(z_t, action_t) → z_(t+1) → decoder → imagined frame_(t+1)
```

The controller evaluates candidate action sequences in latent space and
executes only the first action of the best sequence.

## 2. Environment and data

- Environment: `CartPole-v1` from Gymnasium.
- Render mode: `rgb_array`.
- Input: 64 × 64 RGB frame, converted to `float32` in `[0, 1]`.
- Actions: `0 = push cart left`, `1 = push cart right`.
- Dataset target: 100,000 transitions, collected across at least 500 episodes
  (random-policy episodes will usually require more than 500 episodes).
- Policy during collection: uniformly random actions for the first experiment.
- Split: 80% train, 10% validation, 10% test by whole episode—not by individual
  transition.

Each stored transition is:

```text
(frame_t, action_t, frame_(t+1), done_t, episode_id)
```

The action is the action taken after observing `frame_t`. Terminal transitions
are stored, but a terminal transition must not be used to create a target past
the end of an episode.

Important Gymnasium detail: `terminated` and `truncated` are separate outputs.
Treat either one as the end of an episode for data collection and splitting.

## 3. Model

### 3.1 Image autoencoder

- Encoder: convolutional network, `3 × 64 × 64 → 64`-dimensional latent vector.
- Decoder: transpose-convolutional network, `64 → 3 × 64 × 64`.
- Pixel output: sigmoid, so reconstructed pixels remain in `[0, 1]`.
- Reconstruction loss: mean squared error (MSE).
- Useful diagnostics: MSE, PSNR, and SSIM.

Train the autoencoder on frames from the training episodes. Select the
checkpoint using validation reconstruction loss. Do not use test episodes for
model selection.

### 3.2 Action-conditioned latent dynamics

Use the correctly aligned one-step transition:

```text
z_t = encoder(frame_t)
z_(t+1) = encoder(frame_(t+1))
ẑ_(t+1) = dynamics(z_t, one_hot(action_t))
```

With the configuration below, the dynamics MLP receives `64 + 2 = 66` values:

```text
concat(z_t, one_hot(action_t)) → 66 → 256 → 256 → 64 → ẑ_(t+1)
```

Train the dynamics model against the target `z_(t+1)` produced by the frozen
encoder:

```text
L_dynamics = MSE(ẑ_(t+1), stop_gradient(z_(t+1)))
```

The action is not concatenated with `z_(t-1)` unless a later experiment
explicitly adds recurrent history. The first experiment should stay
one-step, Markov, and easy to debug.

### 3.3 Optional imagined-frame loss

After one-step latent prediction is working, decode the predicted latent and
add a small image loss:

```text
L_image = MSE(decoder(ẑ_(t+1)), frame_(t+1))
L_total = L_dynamics + 0.1 × L_image
```

Do not start with multi-step training. One-step prediction gives a clean first
diagnostic and avoids hiding basic alignment bugs behind compounding error.

## 4. Planning and control

Start with random-shooting MPC:

1. Encode the current frame into `z_t`.
2. Sample candidate action sequences of length 15.
3. Roll each sequence forward using the latent dynamics model.
4. Decode predicted latents only if visual inspection is useful; planning can
   use latent predictions directly.
5. Score each sequence with a simple CartPole objective.
6. Execute only the first action of the best sequence.
7. Re-plan after the next rendered frame arrives.

For a model-based controller, use the environment reward as the evaluation
score when the true simulator state is available for evaluation. For a truly
image-only controller, replace it with a learned latent reward or fixed latent
state proxy in a follow-up experiment.

Once random shooting is stable, replace it with CEM:

- population: 256 action sequences;
- elite count: 32;
- iterations: 4;
- horizon: 15;
- execute the first action and re-plan.

Keep random shooting as a baseline so CEM can be compared against something
simple.

## 5. Evaluation

Report all of the following separately:

- Autoencoder validation MSE, PSNR, and SSIM.
- One-step latent dynamics MSE on held-out test episodes.
- One-step imagined-frame quality on held-out test episodes.
- Open-loop rollout error at horizons 1, 5, and 15.
- Closed-loop CartPole reward and episode length on unseen initial states.
- Baselines: random actions and a native CartPole state-based policy, if one is
  implemented.

The first success criterion is:

> The learned model predicts one-step image transitions better than a naive
> baseline and supports a closed-loop controller that balances the pole longer
> than random actions on unseen episodes.

Do not judge the model only by reconstruction quality. A sharp autoencoder can
still have poor dynamics, and low latent MSE does not automatically imply
good control.

## 6. Experiment order

1. Verify rendering, action labels, episode termination, and saved transition
   alignment with a short manual inspection.
2. Collect the episode-separated dataset.
3. Train and validate the autoencoder.
4. Freeze the encoder and train one-step latent dynamics.
5. Visualize predicted versus actual next frames.
6. Measure multi-step open-loop drift.
7. Run random-shooting MPC.
8. Add CEM only after the baseline works.

## 7. Reproducibility and debugging

- Set seeds for NumPy, PyTorch, and Gymnasium resets.
- Save the configuration, model checkpoints, dataset metadata, and metrics.
- Log the exact environment version and Git commit when available.
- Save fixed test episodes and reuse them for every evaluation.
- Check that `action_t` is paired with `frame_t → frame_(t+1)`.
- Check that no episode appears in more than one split.
- Compare learned dynamics with a persistence baseline: `ẑ_(t+1) = z_t`.

The companion configuration is in [`experiment.yaml`](experiment.yaml).
