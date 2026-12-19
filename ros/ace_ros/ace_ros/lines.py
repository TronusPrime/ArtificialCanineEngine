from ace_msgs.msg import Thought, Want, Feeling



def parse_line(line: str) -> list:
    parts = line.split(" ", 1)
    if parts[0] == "think":
        return [Thought(text=parts[1])]
    if parts[0] == "want":
        ins = parts[1].split(" ")
        if ":" not in ins[0]:
            goal = ins[0]
            target = ""
        else:
            gt = ins[0].split(":")
            goal = gt[0]
            target = gt[1]
        score = float(ins[1])
        source = ins[2].strip("()")
        return [Want(goal=goal, target=target, score=score, source=source)]
    elif parts[0] == "feel":
        feels = []
        chunks = parts[1].split("  ")
        for c in chunks:
            thing = c.split(" ")
            ba = thing[1].split('→')
            b = float(ba[0])
            a = float(ba[1])
            feels.append(Feeling(emotion=thing[0], before=b, after=a))
        return feels
        
    return []