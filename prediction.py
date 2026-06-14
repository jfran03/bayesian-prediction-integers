import numpy as np

# bayesian 0-10 predictor
# goal: predict integer stimuli ranging from 0-10 based on a sequence of past stimuli

#note, i've made some assumptions to make a working protype, will let you know!

SYMBOLS = 11 # stimuli is ints 0-10
STEPS = 100 # how much stimuli to generate
RARITY = 0.1 # make some stimuli more rare, helps with making artificial "surprise"

rng = np.random.default_rng(0) # fixed seed -> reproducible run

# in our case, 0-5 is common, 6-10 is rare. 10% chance
def generate_stimuli():
    res=[]
    world = list(range(SYMBOLS))
    for _ in range(STEPS):
        if rng.random() <= RARITY:
            pool = world[6:] # rare
        else:
            pool = world[:6] # common
        res.append(int(rng.choice(pool)))
    print([res.count(i) for i in range(SYMBOLS)]) # checks how many times it generated ints 0-10
    return res

# making this a class should allow us to have different types of bayesian models
# for this specific scenario, i chose a dirichlet-categorical model
class bayesian_predictor:
    
    # a count for how many times a number has been seen. starts at priors = 1
    # [1, 1, 1, ... 1] length = SYMBOLS
    def __init__(self):
        self.counts = np.full(SYMBOLS, 1, dtype=int)
    
    # Dirichlet mean, EV based on what numbers it's already seen
    def predict(self):
        return self.counts / np.sum(self.counts)
    
    def observe(self, stimulus):
        prediction = self.predict()
        
        # shannon suprisal formula
        surprise = -np.log(prediction[stimulus]) # how unlikely was the stimulus? based on the prediction before the update
        
        # bayes' update
        self.counts[stimulus] += 1
        
        return surprise
    

def main():
    predictor = bayesian_predictor()
    
    somatic = 0
    mem = []
    stimulus = generate_stimuli()
    
    print(f"{'iteration':>2} {'stimuli':>2} {'surprise':>9} {'somatic':>8}  context_gate")
    print("-" * 46)
    for iterate, stimuli in enumerate(stimulus):
        suprisal = predictor.observe(stimuli)
        
        # somatic state
        # using leaky integrator for now, still not too familiar with the domain specific literature on this, sorry!!
        decay = 0.3
        gain = 1
        somatic = somatic * decay + suprisal * gain
        
        threshold = 3.5 # i believe this hyperparameter is the value we want to change, for now, static
        context_gate = somatic > threshold
        
        # theoretically, this gate would be where our RL policy would be? threshold coefficeint will change as more stimuli is observed
        # for now save just the stimuli (number), but "iterate" might be worth keeping in future? (Sofia's burning house and tree analogy)
        if context_gate:
            mem.append(stimuli) 
            
        print(f"{iterate:>7} {stimuli:>8} {suprisal:>9.3f} "
              f"{somatic:>8.3f}{'   STORE' if context_gate else ''}")
    
    print("-" * 46)
    print(f"Stored {len(mem)}/{len(stimulus)} events: "
        f"{[x for x in mem]}")
    
if __name__ == "__main__":
    main()