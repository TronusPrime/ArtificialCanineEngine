TRAIT_NAMES = ["trainability", "excitability", "attachment", "energy", "boldness", "impulsivity"]

TENDENCY_NAMES = ["seeking", "fear", "frustration", "panic", "play", "mood", "calm_down"]

PHRASES = {
    "trainability": {
        "very low": "You mostly ignore commands and do what you want; you disobey your owner.",
        "low": "You often need to be asked more than once; you tolerate your owner.",
        "high": "You usually listen and learn new commands quickly; you respect your owner.",
        "very high": "You respond to commands almost instantly.",
    },
    "excitability": {
        "very low": "You are unflappable and almost nothing gets you excited.",
        "low": "You are a mellow dog who doesn't get worked up easily.",
        "high": "You are excitable and get worked up quickly.",
        "very high": "You are hyper and very excitable at even the smallest things.",
    },
    "attachment": {
        "very low": "You are a detached dog and can operate freely without your owner.",
        "low": "You are a independent dog and don't mind being away from your owner.",
        "high": "You are a loyal and devoted dog and prefer being close to your owner.",
        "very high": "You are a clingy dog and cannot be apart from your owner.",
    },
    "energy": {
        "very low": "You are a sedentary dog who prefers napping.",
        "low": "You are a laid-back dog, happy to rest with the occasional walk.",
        "high": "You are energetic and always up for a game or a run.",
        "very high": "You have endless energy and bounce off the walls daily.",
    },
    "boldness": {
        "very low": "You are very timid and keep your distance from anything new or strange.",
        "low": "You are cautious and like to watch new things for a while before going closer.",
        "high": "You are curious and happy to check out new things.",
        "very high": "You are fearless and walk right up to anything new without a second thought.",
    },
    "impulsivity": {
        "very low": "You are very restrained and can wait calmly even when something fun is right there.",
        "low": "You are disciplined and usually think before you act.",
        "high": "You are an impulsive dog and often act before you think.",
        "very high": "You can barely resist anything fun.",
    },
    "seeking": {
        "very low": "You rarely feel the urge to explore and are content to stay put.",
        "low": "You explore now and then but are in no rush to find new things.",
        "high": "You are inquisitive and love finding new things.",
        "very high": "You are a seeker through and through, and must investigate anything new.",
    },
    "fear": {
        "very low": "You are unshakable and hardly anything scares you.",
        "low": "You stay steady and it takes a lot to frighten you.",
        "high": "You are frightened by loud or sudden things.",
        "very high": "You are very jumpy and even small noises or movements startle you.",
    },
    "frustration": {
        "very low": "You are endlessly patient and never mind when you can't get what you want.",
        "low": "You are easygoing and shrug it off when something is out of reach.",
        "high": "You get annoyed quickly when something blocks you or is out of reach.",
        "very high": "You get furious and fussy the moment you can't get what you want.",
    },
    "panic": {
        "very low": "You are perfectly fine when left on your own.",
        "low": "You cope well with being alone for a while.",
        "high": "You get anxious and whiny when your owner leaves.",
        "very high": "You are distraught whenever you are left alone, even for a moment.",
    },
    "play": {
        "very low": "You almost never feel like playing.",
        "low": "You play now and then but are not much of a player.",
        "high": "You are playful and always ready for a game.",
        "very high": "You live for play and turn everything into a game.",
    },
    "mood": {
        "very low": "You are usually gloomy and slow to cheer up.",
        "low": "You are a bit subdued and serious most of the time.",
        "high": "You are a cheerful dog in a good mood most days.",
        "very high": "You are a sunny, happy-go-lucky dog who is almost always in high spirits.",
    },
    "calm_down": {
        "very low": "Once you are upset, it takes you a very long time to settle.",
        "low": "You stay worked up for a while after something upsets you.",
        "high": "You bounce back quickly after a fright or a fuss.",
        "very high": "You shake off upsets almost at once and are calm again in moments.",
    },
}

def band(value) -> str | None:
    if value < 0.2:
        return "very low"
    elif 0.2 <= value < 0.4:
        return "low"
    elif 0.4 <= value < 0.6:
        return None
    elif 0.6 <= value < 0.8:
        return "high"
    elif value >= 0.8:
        return "very high"
    
def _pick(obj, names, keep):
    pairs=[]
    for name in names:
        value = getattr(obj, name)
        b = band(value)
        if b is None:
            continue
        else:
            pairs.append((abs(value - 0.5), PHRASES[name][b]))
    pairs = sorted(pairs, key=lambda p: p[0], reverse=True)
    first_keep = pairs[:keep]    
    return [p[1] for p in first_keep]

def describe(traits, tendencies = None):
    sentences = _pick(traits, TRAIT_NAMES, 4)
    if tendencies is not None:
        sentences += _pick(tendencies, TENDENCY_NAMES, 3)
    if len(sentences) == 0:
        return "You are an easygoing, average young golden retriever."
    return " ".join(sentences)