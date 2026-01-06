import pickle

path = 'src/OK_VQA/ok_vqa_qa_img2llm.pkl'

f = open(path, 'rb')
data = pickle.load(f)
print(len(data))
print(type(data))
img_id = "5528665"
img_to_context = data[img_id]
for k, v in img_to_context.items():
    print(k)
    print(len(v))
    pass
"""
pkl 文件格式; 长度 5046 每个key对应的value长度 30 
{
    'image_id': {
        'question': [str],
        'answers': [str],
        'captions': [str]
    },
    ...
}
"""