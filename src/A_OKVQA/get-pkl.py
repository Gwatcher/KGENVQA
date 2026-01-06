import pickle

path = 'src/A_OKVQA/a-ok_vqa_qa_img2llm.pkl'

f = open(path, 'rb')
data = pickle.load(f)
print(len(data))
print(type(data))
# for k, v in data.items():
#     print(k)
#     print(len(v))
#     break
img_id = "22jbM6gDxdaMaunuzgrsBB"
img_to_context = data[img_id]
for k, v in img_to_context.items():
    print(k)
    print(v)
    print(len(v))
    pass
"""
pkl 文件格式 长度; 1145 每个key对应的value长度 31
{
    'image_id': {
        'question': [str],
        'answers': [str],
        'captions': [str]
    },
    ...
}
"""