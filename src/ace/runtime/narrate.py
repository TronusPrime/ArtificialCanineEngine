from ace.contracts import GOAL_TARGETS
from ace.core.emotions import NEED_THRESHOLD

GOAL_ACTIONS = {
    "play_with": "play with the {}",
    "investigate": "investigate the {}",
    "retreat_from": "back away from the {}",
    "steal": "grab the {} and run off with it",
    "chew": "chew on the {}",
    "bark_at": "bark at the {}",
    "explore": "explore around",
    "go_to_owner": "go to your owner",
    "follow_owner": "follow your owner",
    "seek_attention": "nudge your owner for attention",
    "look_to_owner": "look to your owner for a cue",
    "wait_by_door": "wait by the door for your owner",
    "rest": "lie down and rest",
    "recharge": "go to your bed and recharge",
    "sit": "sit down",
    "lie_down": "lie down where you are",
    "drop_item": "drop what you are holding",
    "zoomies": "do zoomies",
}

EMOTION_MAP = {
    "fear": "scared",
    "play": "playful",
    "panic": "panicked",
    "frustration": "frustrated",
    "seeking": "curious"
}

def thing_name(entity_id, moment) -> str:
    if moment.owner and entity_id == moment.owner.entity_id:
        return "person"
    for thing in moment.things:
        if entity_id == thing.entity_id:
            return thing.category
    
def label(candidate, moment) -> str:
    goal = candidate.goal
    if GOAL_TARGETS[goal]:
        thing = thing_name(candidate.target, moment)
    else:
        return GOAL_ACTIONS[goal]
    return GOAL_ACTIONS[goal].format(thing)

def situation_text(moment) -> str:
    view = []
    if moment.owner:
        view.append("owner")

    for thing in moment.things:
        view.append(thing.category)
    if view:
        view_sentence = "seeing: " + ", ".join(view)
    else:
        view_sentence = "seeing: nothing"

    biggest_emotion = max(EMOTION_MAP, key=lambda name: getattr(moment.emotions, name))
    if getattr(moment.emotions, biggest_emotion) > 0.3:
        strongest_emo_sentence = f"feeling: {EMOTION_MAP[biggest_emotion]}"
    else:
        strongest_emo_sentence = "feeling: calm"
        
    needs = []
    battery_sentence = "battery: "
    if moment.needs.play > NEED_THRESHOLD:
        needs.append("play")
    if moment.needs.social > NEED_THRESHOLD:
        needs.append("social")
    if moment.needs.novelty > NEED_THRESHOLD:
        needs.append("novelty")
    
    if needs:
        needs_sentence = "needs: " + ", ".join(needs)
    else:
        needs_sentence = "needs: none"
        
    if moment.needs.battery < 0.4:
        battery_sentence += "low"
    else:
        battery_sentence += "high"
    
    return " | ".join([view_sentence, strongest_emo_sentence, needs_sentence, battery_sentence])
