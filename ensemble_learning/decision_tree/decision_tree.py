import math

def calculate_entropy(labels):
    total = len(labels)
    cat = {}
    prob = {}
    entropy = 0
    for label in labels:
        if label not in cat.keys():
            cat[label] = 1
        else:
            cat[label] += 1
    for key, item in cat.items():
        prob[key] = item / total
    for value in prob.values():
        if value > 0:
            entropy -= value * math.log2(value)
    return entropy

# test
# labels = ['A', 'A','B']
# print(calculate_entropy(labels=labels))

def calculate_information_gain(data, labels, feature_index):
    base_entropy = calculate_entropy(labels=labels)
    grouped_labels = {}
    for i in range(len(data)):
        feature_value = data[i][feature_index]
        label = labels[i]
        if feature_value not in grouped_labels:
            grouped_labels[feature_value] = [label]
        else:
            grouped_labels[feature_value].append(label)
    
    new_entropy = 0
    for value in grouped_labels.values():
        new_entropy += len(value) / len(data) * calculate_entropy(value)
    return (base_entropy - new_entropy)

#test2
# data = [
#     ['晴', '热'],
#     ['雨', '冷'],
#     ['阴', '热'],
#     ['晴', '冷']
# ]
# labels = ['去', '不去', '去', '不去']
# feature_index = 1  # 0代表按第一列“天气”切分
# print(calculate_information_gain(data=data, labels=labels, feature_index=feature_index))

