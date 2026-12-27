"""Truncated diffusion trajectories and adjoint matching for a single prompt."""

import torch

from .motion import motion_cost

WEIGHTS = (1, 1, 1, 1, 1, 1, 0.8, 0.6, 0.4, 0.2)


def cost_multiplier(step):
    for end, weight in [(30, 50), (50, 30), (100, 10), (200, 5)]:
        if step < end:
            return weight
    return 1


def trajectory(model, target, scale, rng):
    """Collect states and local cost gradients without backpropagating across steps."""
    model.net.eval()
    x = model.initial_noise(rng)
    context = torch.cat([model.empty, model.text])
    states, gradients = [], []
    for t, weight in zip(model.schedule.times, WEIGHTS):
        states.append(x)
        x = x.detach().requires_grad_()
        velocity, current = model.predict_with_flow(torch.cat([x, x]), t, context, hard=False)
        cost = scale * weight * motion_cost(current, target)
        gradients.append(torch.autograd.grad(cost, x)[0].float())
        x = model.advance(x, t, velocity, rng)
    return torch.cat(states), gradients


def adjoints(model, states, times, gradients):
    """Propagate the zero terminal condition through the frozen dynamics."""
    targets = torch.zeros_like(states)
    base = torch.zeros_like(states)
    a = torch.zeros_like(states[:1], dtype=torch.float32)
    # Preserve the original indexing: slot zero stays zero and k uses cost k-1.
    with model.net.disable_adapter():
        for k in range(len(times) - 1, 0, -1):
            x = states[k:k+1].detach().requires_grad_()
            velocity = model.predict(x, times[k], model.text)
            mean, _ = model.schedule.transition(x, velocity, times[k])
            drift = ((mean - x) * a).sum()
            a = a + torch.autograd.grad(drift, x)[0] + gradients[k-1]
            targets[k] = a[0]
            base[k] = velocity.detach()[0]
    return targets, base


def matching_loss(model, states, gradients, threshold):
    times = model.schedule.times[:len(states)]
    targets, base = adjoints(model, states, times, gradients)
    text = model.text
    if torch.rand(()) < 0.2:
        text = model.empty
        with torch.no_grad(), model.net.disable_adapter():
            base = model.predict(states, times, text.expand(len(times), -1, -1))

    model.net.train()
    velocity = model.predict(states, times, text.expand(len(times), -1, -1))
    mean, sigma = model.schedule.transition(states, velocity, times)
    frozen, _ = model.schedule.transition(states, base, times)
    control = (mean - frozen) / sigma
    losses = (control + sigma * targets).square().flatten(1).sum(1)
    norms = losses.detach().sqrt()
    cutoff = torch.quantile(norms, 0.9)
    if threshold is not None:
        cutoff = 0.9 * threshold + 0.1 * cutoff
    keep = norms < cutoff
    return (losses[keep].mean() if keep.any() else losses.mean()), cutoff


def fit(model, target, config, output):
    params = [p for p in model.net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"],
                                  betas=(0.9, 0.95), weight_decay=0)
    warmup = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(step / 20, 1))
    model.net.get_base_model().enable_gradient_checkpointing()
    rng = torch.Generator("cuda").manual_seed(config["seed"])
    threshold = None
    for step in range(config["steps"]):
        optimizer.zero_grad(set_to_none=True)
        scale = config["motion_weight"] * cost_multiplier(step)
        states, gradients = trajectory(model, target, scale, rng)
        loss, threshold = matching_loss(model, states, gradients, threshold)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step + 1}")
        loss.backward()
        optimizer.step()
        warmup.step()
        print(f"Step {step+1}/{config['steps']}  loss {loss.item():.5f}", flush=True)
        if (step + 1) % config["save_every"] == 0 or step + 1 == config["steps"]:
            path = output / f"step-{step+1:04d}"
            model.net.save_pretrained(path)
            print(f"Saved {path}")
