def prompt(processor,text,history):
    message=text.strip()+' Recent actions: '+(','.join(history) or 'none')+'.'
    return processor.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':message}]}],
                                         tokenize=False,add_generation_prompt=True)
