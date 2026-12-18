import laya, time

agent = laya.load("convaiinnovations/laya", subfolder="multilingual", device="cpu")

state = "আমার বাচ্চার তিন দিন ধরে জ্বর, আজকে গায়ে লাল লাল দানা উঠেছে, চোখও লাল।"
questions = {
    "rash": {"type": "choice", "instructions": "Does the caregiver report a rash?",
             "criteria": {"present": "rash reported", "absent": "rash denied",
                          "not_discussed": "rash not mentioned"}},
    "red_eyes": {"type": "choice", "instructions": "Does the caregiver report red eyes?",
                 "criteria": {"present": "red eyes reported", "absent": "red eyes denied",
                              "not_discussed": "eyes not mentioned"}},
}

t = time.time()
result = agent.predict(state, questions)
print(result["answers"])
print(f"{(time.time()-t)*1000:.0f} ms")
