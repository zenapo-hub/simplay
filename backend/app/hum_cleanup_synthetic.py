"""Generated symbolic melodies with simulated humming errors, for cleanup pretraining."""
import hashlib
import numpy as np
import torch
from app.hum_cleanup import sequence_features


def synthetic_example(rng):
    length=int(rng.integers(16,57));tonic=int(rng.integers(45,61))
    scales=[np.array([0,2,4,5,7,9,11]),np.array([0,2,3,5,7,8,10]),
            np.array([0,2,3,5,7,8,11]),np.arange(12)]
    kind=int(rng.choice(4,p=[.5,.2,.15,.15]));scale=scales[kind]
    degrees=[int(rng.integers(1,len(scale)-1))]
    for _ in range(length-1):
        step=int(rng.choice([-2,-1,0,1,2],p=[.08,.18,.46,.20,.08]))
        degrees.append(int(np.clip(degrees[-1]+step,0,len(scale)-1)))
    intended=tonic+scale[np.array(degrees)]
    # Chromatic and minor melodies are true clean targets, not errors to remove.
    mistake=(rng.random(length)<rng.uniform(.08,.25))*rng.choice([-1,1],length)
    if rng.random()<.3:mistake[:]=0
    drift=float(rng.uniform(-.3,.3))+np.linspace(0,float(rng.uniform(-.18,.18)),length)
    observed=intended+mistake+drift+rng.normal(0,.09,length)
    bases=np.rint(observed)
    observations=np.repeat(observed[:,None],4,axis=1)+rng.normal(0,.025,(length,4))
    observations[:,2]+=rng.normal(0,.15,length)
    observations[:,3]+=rng.normal(0,.1,length)
    durations=rng.choice([.18,.24,.3,.45,.6],length,p=[.1,.2,.4,.2,.1])
    gaps=np.zeros(length);gaps[::int(rng.integers(6,12))]=rng.uniform(.15,.3)
    evidence={'bases':bases,'observations':observations,
              'quality':np.column_stack([rng.uniform(.8,.99,length),rng.uniform(.02,.2,length)]),
              'durations':durations,'gaps':gaps}
    residual=intended-bases
    labels=np.clip(residual,-2,2).astype(int)+2;mask=abs(residual)<=2
    signature=hashlib.sha256((intended-intended[0]).astype(np.int16).tobytes()).hexdigest()
    return (torch.from_numpy(sequence_features(evidence))[None],torch.tensor(labels),
            torch.tensor(mask),signature,kind)
