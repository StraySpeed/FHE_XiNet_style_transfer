"""Training-only ReLU to HerPN transition; deployed model classes stay unchanged."""
import copy
import torch
from torch import nn
import torch.nn.functional as F
from fhe_xinet.activations import AESPAHerPN, Polynomial


class BlendedHerPN(nn.Module):
    def __init__(self, herpn):
        super().__init__()
        self.herpn = herpn
        self.alpha = 0.

    def forward(self, x):
        # No BN observations or unused-affine gradients during pure ReLU.
        if self.alpha == 0.:
            return F.relu(x)
        if self.alpha == 1.:
            return self.herpn(x)
        return (1-self.alpha)*F.relu(x) + self.alpha*self.herpn(x)


def enabled(args):
    return getattr(args, 'curriculum', 'none') == 'relu_to_herpn'


def attach(model):
    for name, module in list(model.named_modules()):
        if isinstance(module, AESPAHerPN):
            parent, _, attribute = name.rpartition('.')
            setattr(model.get_submodule(parent), attribute, BlendedHerPN(module))
    return model


def at_step(args, completed_steps):
    """Schedule for the next optimizer step; completed_steps is zero-based."""
    if not enabled(args):
        return dict(alpha=1., phase='frozen_bn' if getattr(args,'freeze_after',None) is not None
                    and completed_steps>=args.freeze_after else 'batch_bn')
    r,b=args.relu_steps,args.blend_steps
    if completed_steps<r:
        return dict(alpha=0.,phase='relu')
    if completed_steps<r+b:
        return dict(alpha=(completed_steps-r+1)/b,phase='blend')
    return dict(alpha=1.,phase='frozen_bn' if completed_steps>=args.freeze_after else 'herpn_bn')


def set_step(model,args,completed_steps):
    schedule=at_step(args,completed_steps)
    for layer in model.modules():
        if isinstance(layer,BlendedHerPN):
            layer.alpha=schedule['alpha']
    return schedule


def expected_bn_updates(args,done):
    end=min(done,args.freeze_after) if getattr(args,'freeze_after',None) is not None else done
    return max(0,end-args.relu_steps) if enabled(args) else end


def activation_sites(model):
    """Exactly one range hook per effective activation, not per blended branch."""
    excluded=[]
    for name,layer in model.named_modules():
        if any(name.startswith(prefix+'.') for prefix in excluded):
            continue
        if isinstance(layer,BlendedHerPN):
            excluded.append(name)
            yield name,layer
        elif isinstance(layer,(Polynomial,nn.ReLU,AESPAHerPN)):
            yield name,layer


@torch.no_grad()
def evaluation_model(model):
    """Return model + inference activation type; blends are evaluation-only."""
    blended=[m for m in model.modules() if isinstance(m,BlendedHerPN)]
    if not blended:
        return model.export(), model.activation
    alphas={m.alpha for m in blended}
    if len(alphas)!=1:
        raise ValueError('All activation sites must use the same transition coefficient')
    alpha=next(iter(alphas))
    result=copy.deepcopy(model).eval()
    if alpha not in (0.,1.):
        return result,None  # Never write a hybrid graph as an FHE checkpoint.
    for name,layer in list(result.named_modules()):
        if isinstance(layer,BlendedHerPN):
            parent,_,attribute=name.rpartition('.')
            setattr(result.get_submodule(parent),attribute,nn.ReLU() if alpha==0. else layer.herpn)
    result.activation='relu' if alpha==0. else 'aespa_herpn'
    return result.export(),result.activation


def training_model_from_state(state):
    from fhe_xinet.student import make_model
    from types import SimpleNamespace
    cfg=state['config'];args=SimpleNamespace(**cfg)
    model=make_model(cfg['activation'],width=cfg.get('width','c64'),
                     residual_blocks=cfg.get('residual_blocks',3))
    if enabled(args):
        attach(model)
    model.load_state_dict(state['model'])
    set_step(model,args,max(0,state['step']-1))
    return model.eval()
