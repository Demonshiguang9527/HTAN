import gc, numpy as np, pickle
import tensorflow as tf
from keras.models import Model
from keras import backend as K
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from keras.layers import Input, Masking, Dense, Dropout, concatenate, LayerNormalization
from keras.layers import MultiHeadAttention, Add, Multiply, Lambda
from keras.regularizers import l2
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import f1_score
from itertools import product
import os

def apply_modality_missing(data, missing_rate=0.7):
    num_samples = data.shape[0]
    missing_ind = np.random.rand(num_samples) < missing_rate
    data_with_missing = data.copy()
    for i in range(num_samples):
        if missing_ind[i]:
            data_with_missing[i] = 0

    expanded_missing_ind = np.repeat(missing_ind[:, np.newaxis], data.shape[1], axis=1)
    return data_with_missing, expanded_missing_ind.astype(float)

def create_missing_aware_inputs(text, audio, video, missing_rate=0.7):
    text_missing, text_missing_ind = apply_modality_missing(text, missing_rate)
    audio_missing, audio_missing_ind = apply_modality_missing(audio, missing_rate)
    video_missing, video_missing_ind = apply_modality_missing(video, missing_rate)
    
    return (text_missing, audio_missing, video_missing, 
            text_missing_ind, audio_missing_ind, video_missing_ind)

class MissingModalityGenerator(tf.keras.layers.Layer):
    def __init__(self, output_dim, l2_reg=0.001, **kwargs):
        super(MissingModalityGenerator, self).__init__(**kwargs)
        self.output_dim = output_dim
        self.l2_reg = l2_reg
        
    def build(self, input_shape):
        self.dense_layers = []
        for shape in input_shape:
            self.dense_layers.append(Dense(
                self.output_dim, 
                activation='relu',
                kernel_regularizer=l2(self.l2_reg)
            ))
        self.combine_layer = Dense(
            self.output_dim, 
            activation='tanh',
            kernel_regularizer=l2(self.l2_reg)
        )
        super(MissingModalityGenerator, self).build(input_shape)
        
    def call(self, inputs):
        processed = []
        for i, inp in enumerate(inputs):
            processed.append(self.dense_layers[i](inp))

        if len(processed) > 1:
            combined = tf.reduce_mean(processed, axis=0)
        else:
            combined = processed[0]
            
        return self.combine_layer(combined)
    
    def get_config(self):
        config = super(MissingModalityGenerator, self).get_config()
        config.update({'output_dim': self.output_dim, 'l2_reg': self.l2_reg})
        return config

# 门控融合层
class GatedFusion(tf.keras.layers.Layer):
    def __init__(self, units, l2_reg=0.001, **kwargs):
        super(GatedFusion, self).__init__(**kwargs)
        self.units = units
        self.l2_reg = l2_reg
        
    def build(self, input_shape):
        self.dense_x = Dense(self.units, activation='tanh', 
                            kernel_regularizer=l2(self.l2_reg))
        self.dense_y = Dense(self.units, activation='sigmoid', 
                            kernel_regularizer=l2(self.l2_reg))
        super(GatedFusion, self).build(input_shape)
        
    def call(self, inputs):
        x, y = inputs
        gate = self.dense_y(y)
        transformed = self.dense_x(x)
        return Multiply()([transformed, gate])
    
    def get_config(self):
        config = super(GatedFusion, self).get_config()
        config.update({'units': self.units, 'l2_reg': self.l2_reg})
        return config

# 三元组跨模态注意力层
class TripletCrossAttention(tf.keras.layers.Layer):
    def __init__(self, num_heads, key_dim, l2_reg=0.001, **kwargs):
        super(TripletCrossAttention, self).__init__(**kwargs)
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.l2_reg = l2_reg
        
    def build(self, input_shape):
        # [query, key_value1, key_value2]
        self.attention_layer = MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.key_dim,
            kernel_regularizer=l2(self.l2_reg)
        )
        super(TripletCrossAttention, self).build(input_shape)
        
    def call(self, inputs):
        query, key_value1, key_value2 = inputs

        combined_key_value = Add()([key_value1, key_value2])
        return self.attention_layer(query, combined_key_value)
    
    def get_config(self):
        config = super(TripletCrossAttention, self).get_config()
        config.update({
            'num_heads': self.num_heads,
            'key_dim': self.key_dim,
            'l2_reg': self.l2_reg
        })
        return config

def transformer_block(inputs, num_heads, key_dim, ff_dim, dropout_rate, l2_reg):
    # Self-attention
    attn_output = MultiHeadAttention(
        num_heads=num_heads, 
        key_dim=key_dim,
        kernel_regularizer=l2(l2_reg)
    )(inputs, inputs)
    attn_output = Dropout(dropout_rate)(attn_output)
    out1 = LayerNormalization(epsilon=1e-6)(inputs + attn_output)
    
    # Feed-forward network
    ff_output = Dense(ff_dim, activation='relu', kernel_regularizer=l2(l2_reg))(out1)
    ff_output = Dropout(dropout_rate)(ff_output)
    ff_output = Dense(inputs.shape[-1], kernel_regularizer=l2(l2_reg))(ff_output)
    ff_output = Dropout(dropout_rate)(ff_output)
    return LayerNormalization(epsilon=1e-6)(out1 + ff_output)

# 多模态融合函数
def multi_modal_fusion(x, y, z, num_heads, key_dim, l2_reg, fusion_dim=256):
    # 使用三元组跨模态注意力
    x_att = TripletCrossAttention(num_heads, key_dim, l2_reg)([x, y, z])
    y_att = TripletCrossAttention(num_heads, key_dim, l2_reg)([y, x, z])
    z_att = TripletCrossAttention(num_heads, key_dim, l2_reg)([z, x, y])
    
    # 注意力融合
    x_att_fused = GatedFusion(fusion_dim, l2_reg)([x, x_att])
    y_att_fused = GatedFusion(fusion_dim, l2_reg)([y, y_att])
    z_att_fused = GatedFusion(fusion_dim, l2_reg)([z, z_att])
    
    # 跨模态融合
    multimodal_fusion = concatenate([x_att_fused, y_att_fused, z_att_fused])
    multimodal_fusion = MultiHeadAttention(
        num_heads=num_heads//2, 
        key_dim=key_dim,
        kernel_regularizer=l2(l2_reg)
    )(multimodal_fusion, multimodal_fusion)
    
    # 模态特定门控融合
    x_gated = GatedFusion(fusion_dim, l2_reg)([x, multimodal_fusion])
    y_gated = GatedFusion(fusion_dim, l2_reg)([y, multimodal_fusion])
    z_gated = GatedFusion(fusion_dim, l2_reg)([z, multimodal_fusion])
    
    return x_gated, y_gated, z_gated


def HTAN(max_utt_len, output_dim, 
                        learning_rate=0.0005, dropout_rate=0.6, 
                        l2_reg=0.002, num_heads=12, key_dim=64):
    
    text_input = Input(shape=(max_utt_len, train_text.shape[2]), name='text_input')
    audio_input = Input(shape=(max_utt_len, train_audio.shape[2]), name='audio_input')
    video_input = Input(shape=(max_utt_len, train_video.shape[2]), name='video_input')
    text_missing_ind = Input(shape=(max_utt_len,), name='text_missing_ind')
    audio_missing_ind = Input(shape=(max_utt_len,), name='audio_missing_ind')
    video_missing_ind = Input(shape=(max_utt_len,), name='video_missing_ind')
    
    text_gen = MissingModalityGenerator(train_text.shape[2], l2_reg)(
        [audio_input, video_input])
    
    final_text = Lambda(lambda x: tf.where(
        tf.expand_dims(x[0], -1) > 0.5, x[1], x[2]))(
        [text_missing_ind, text_gen, text_input])
    
    audio_gen = MissingModalityGenerator(train_audio.shape[2], l2_reg)(
        [text_input, video_input])
    final_audio = Lambda(lambda x: tf.where(
        tf.expand_dims(x[0], -1) > 0.5, x[1], x[2]))(
        [audio_missing_ind, audio_gen, audio_input])
    
    video_gen = MissingModalityGenerator(train_video.shape[2], l2_reg)(
        [text_input, audio_input])
    final_video = Lambda(lambda x: tf.where(
        tf.expand_dims(x[0], -1) > 0.5, x[1], x[2]))(
        [video_missing_ind, video_gen, video_input])
    
    def process_inputs(inp):
        x = Masking(mask_value=0.0)(inp)
        x = Dense(1024, kernel_regularizer=l2(l2_reg))(x)
        x = LayerNormalization()(x)
        return x
    
    masked_text = process_inputs(final_text)
    masked_audio = process_inputs(final_audio)
    masked_video = process_inputs(final_video)

    # Transformer blocks with residual connections
    text_features = []
    audio_features = []
    video_features = []
    
    for i in range(9):
        masked_text = transformer_block(masked_text, num_heads, key_dim, 256, dropout_rate, l2_reg)
        masked_audio = transformer_block(masked_audio, num_heads, key_dim, 256, dropout_rate, l2_reg)
        masked_video = transformer_block(masked_video, num_heads, key_dim, 256, dropout_rate, l2_reg)
        
        if i % 3 == 0:
            text_features.append(masked_text)
            audio_features.append(masked_audio)
            video_features.append(masked_video)
    
    fused_text = concatenate(text_features) if len(text_features) > 1 else text_features[0]
    fused_audio = concatenate(audio_features) if len(audio_features) > 1 else audio_features[0]
    fused_video = concatenate(video_features) if len(video_features) > 1 else video_features[0]
    
    fused_text, fused_audio, fused_video = multi_modal_fusion(
        fused_text, fused_audio, fused_video, num_heads//2, key_dim, l2_reg, fusion_dim=256)

    text_audio_fused = GatedFusion(256, l2_reg)([fused_text, fused_audio])
    text_video_fused = GatedFusion(256, l2_reg)([fused_text, fused_video])
    audio_video_fused = GatedFusion(256, l2_reg)([fused_audio, fused_video])
    
    combined = concatenate([
        text_audio_fused, 
        text_video_fused, 
        audio_video_fused
    ])

    combined = MultiHeadAttention(
        num_heads=num_heads//2, 
        key_dim=key_dim,
        kernel_regularizer=l2(l2_reg)
    )(combined, combined)
    combined = LayerNormalization(epsilon=1e-6)(combined)

    # Deep MLP with 5 layers
    mlp = Dense(768, activation='relu', kernel_regularizer=l2(l2_reg))(combined)
    mlp = Dropout(dropout_rate)(mlp)
    mlp = Dense(512, activation='relu', kernel_regularizer=l2(l2_reg))(mlp)
    mlp = Dropout(dropout_rate)(mlp)
    mlp = Dense(256, activation='relu', kernel_regularizer=l2(l2_reg))(mlp)
    mlp = Dropout(dropout_rate)(mlp)
    mlp = Dense(128, activation='relu', kernel_regularizer=l2(l2_reg))(mlp)
    mlp = Dropout(dropout_rate)(mlp)
    output = Dense(output_dim, activation='softmax', kernel_regularizer=l2(l2_reg))(mlp)

    model = Model(inputs=[text_input, audio_input, video_input, 
                         text_missing_ind, audio_missing_ind, video_missing_ind], 
                 outputs=output)
    model.compile(
        loss='categorical_crossentropy',
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        metrics=['accuracy']
    )
    return model

def calc_test_result(result, test_label, test_mask, print_detailed_results=False):
    true_label=[]
    predicted_label=[]
    for i in range(result.shape[0]):
        for j in range(result.shape[1]):
            if test_mask[i,j]==1:
                true_label.append(np.argmax(test_label[i,j] ))
                predicted_label.append(np.argmax(result[i,j] ))
    if print_detailed_results:
        print("Confusion Matrix :") 
        print(confusion_matrix(true_label, predicted_label))
        print("Classification Report :") 
        print(classification_report(true_label, predicted_label))
    
    accuracy = accuracy_score(true_label, predicted_label)
    f1 = f1_score(true_label, predicted_label, average='macro')
    
    if print_detailed_results:
        print("Classification Report :")
        print(classification_report(true_label, predicted_label))
        
    print(f"Accuracy: {accuracy:.4f}, Macro F1: {f1:.4f}")
    return accuracy, f1

def create_one_hot_labels(train_label, test_label):
    maxlen = int(max(train_label.max(), test_label.max()))
    train = np.zeros((train_label.shape[0], train_label.shape[1], maxlen+1))
    test = np.zeros((test_label.shape[0], test_label.shape[1], maxlen+1))
    for i in range(train_label.shape[0]):
        for j in range(train_label.shape[1]):
            train[i,j,train_label[i,j]] = 1
    for i in range(test_label.shape[0]):
        for j in range(test_label.shape[1]):
            test[i,j,test_label[i,j]] = 1
    return train, test

def create_mask(train_data, test_data, train_length, test_length):
    train_mask = np.zeros((train_data.shape[0], train_data.shape[1]), dtype='float')
    for i in range(len(train_length)):
        train_mask[i, :train_length[i]] = 1.0
    test_mask = np.zeros((test_data.shape[0], test_data.shape[1]), dtype='float')
    for i in range(len(test_length)):
        test_mask[i, :test_length[i]] = 1.0
    return train_mask, test_mask

def normalize_features(data):
    mean = np.mean(data, axis=(0, 1))
    std = np.std(data, axis=(0, 1))
    return (data - mean) / (std + 1e-8)

(train_text, train_label, test_text, test_label, max_utt_len, train_len, test_len) = pickle.load(open('./input/text.pickle', 'rb'))
(train_audio, _, test_audio, _, _, _, _) = pickle.load(open('./input/audio.pickle', 'rb'))
(train_video, _, test_video, _, _, _, _) = pickle.load(open('./input/video.pickle', 'rb'))

train_label, test_label = create_one_hot_labels(train_label.astype('int'), test_label.astype('int'))
train_mask, test_mask = create_mask(train_text, test_text, train_len, test_len)

num_train = int(len(train_text)*0.8)
train_text, dev_text = train_text[:num_train, :, :], train_text[num_train:, :, :]
train_audio, dev_audio = train_audio[:num_train, :, :], train_audio[num_train:, :, :]
train_video, dev_video = train_video[:num_train, :, :], train_video[num_train:, :, :]
train_label, dev_label = train_label[:num_train, :, :], train_label[num_train:, :, :]
train_mask, dev_mask = train_mask[:num_train, :], train_mask[num_train:, :]

train_text = normalize_features(train_text)
test_text = normalize_features(test_text)
train_audio = normalize_features(train_audio)
test_audio = normalize_features(test_audio)
train_video = normalize_features(train_video)
test_video = normalize_features(test_video)

param_grid = {
    'learning_rate': [0.0005],
    'dropout_rate': [0.4],
    'l2_reg': [0.001],
    'num_heads': [16],
    'key_dim': [64],
    'missing_rate': [0.3]
}

best_scores = {}
best_params = {}
best_model_weights = {}
results = []

param_combinations = list(product(*param_grid.values()))

for idx, params in enumerate(param_combinations):
    lr, dropout_rate, l2_reg, num_heads, key_dim, missing_rate = params
    
    print(f"\n\n=== 正在测试组合 {idx+1}/{len(param_combinations)} ===")
    print(f"参数: learning_rate={lr}, dropout_rate={dropout_rate}, l2_reg={l2_reg}, "
          f"num_heads={num_heads}, key_dim={key_dim}, missing_rate={missing_rate}")
    
    (train_text_missing, train_audio_missing, train_video_missing, 
     train_text_miss_ind, train_audio_miss_ind, train_video_miss_ind) = create_missing_aware_inputs(
        train_text, train_audio, train_video, missing_rate)
    
    (dev_text_missing, dev_audio_missing, dev_video_missing, 
     dev_text_miss_ind, dev_audio_miss_ind, dev_video_miss_ind) = create_missing_aware_inputs(
        dev_text, dev_audio, dev_video, missing_rate)
    
    (test_text_missing, test_audio_missing, test_video_missing, 
     test_text_miss_ind, test_audio_miss_ind, test_video_miss_ind) = create_missing_aware_inputs(
        test_text, test_audio, test_video, missing_rate)

    K.clear_session()
    gc.collect()

    model = HTAN(
        max_utt_len=max_utt_len,
        output_dim=train_label.shape[2],
        learning_rate=lr,
        dropout_rate=dropout_rate,
        l2_reg=l2_reg,
        num_heads=num_heads,
        key_dim=key_dim
    )
    
    model_path = f'temp_model_{idx}.weights.h5'
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, verbose=1, restore_best_weights=True),
        ModelCheckpoint(
            filepath=model_path, 
            monitor='val_loss', 
            save_best_only=True, 
            save_weights_only=True,
            verbose=1
        ),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1)
    ]

    print("开始训练...")
    history = model.fit(
        [
            train_text_missing, train_audio_missing, train_video_missing,
            train_text_miss_ind, train_audio_miss_ind, train_video_miss_ind
        ], 
        train_label,
        epochs=100,
        batch_size=64,
        validation_data=([
            dev_text_missing, dev_audio_missing, dev_video_missing,
            dev_text_miss_ind, dev_audio_miss_ind, dev_video_miss_ind
        ], dev_label),
        callbacks=callbacks,
        verbose=2
    )

    model.load_weights(model_path)
    dev_result = model.predict([
        dev_text_missing, dev_audio_missing, dev_video_missing,
        dev_text_miss_ind, dev_audio_miss_ind, dev_video_miss_ind
    ])
    _, dev_f1 = calc_test_result(dev_result, dev_label, dev_mask)
    
    current_score = dev_f1

    if missing_rate not in best_scores or current_score > best_scores[missing_rate]:
        best_scores[missing_rate] = current_score
        best_params[missing_rate] = params
        best_model_weights[missing_rate] = model.get_weights()
        print(f"发现新的最佳参数用于缺失率 {missing_rate}! F1: {current_score:.4f}")

    print(f"\n当前参数组合: learning_rate={lr}, dropout_rate={dropout_rate}, l2_reg={l2_reg}, "
          f"num_heads={num_heads}, key_dim={key_dim}, missing_rate={missing_rate}")
    print(f"验证集 F1: {dev_f1:.4f}")
    
    del model
    gc.collect()
    if os.path.exists(model_path):
        os.remove(model_path)
        print(f"已删除临时模型文件: {model_path}")

print("\n\n=== 参数搜索完成 ===")
final_results = {}

for missing_rate in param_grid['missing_rate']:
    if missing_rate in best_params:
        print(f"\n=== 评估缺失率 {missing_rate} 的最佳模型 ===")
        lr, dropout_rate, l2_reg, num_heads, key_dim, _ = best_params[missing_rate]
        

        (test_text_missing, test_audio_missing, test_video_missing, 
        test_text_miss_ind, test_audio_miss_ind, test_video_miss_ind) = create_missing_aware_inputs(
            test_text, test_audio, test_video, missing_rate)
        
        K.clear_session()
        gc.collect()
        model = HTAN(
            max_utt_len=max_utt_len,
            output_dim=train_label.shape[2],
            learning_rate=lr,
            dropout_rate=dropout_rate,
            l2_reg=l2_reg,
            num_heads=num_heads,
            key_dim=key_dim
        )

        model.set_weights(best_model_weights[missing_rate])

        test_result = model.predict([
            test_text_missing, test_audio_missing, test_video_missing,
            test_text_miss_ind, test_audio_miss_ind, test_video_miss_ind
        ])
        test_acc, test_f1 = calc_test_result(test_result, test_label, test_mask, print_detailed_results=True)

        final_results[missing_rate] = {
            'params': best_params[missing_rate],
            'accuracy': test_acc,
            'f1': test_f1
        }
        print(f"缺失率 {missing_rate} 测试结果 - 准确率: {test_acc:.4f}, F1: {test_f1:.4f}")

with open('final_results.pkl', 'wb') as f:
    pickle.dump(final_results, f)
print("所有结果已保存为 'final_results.pkl'")

print("\n\n=== 最佳参数组合汇总 ===")
for missing_rate, results in final_results.items():
    params = results['params']
    print(f"\n缺失率 {missing_rate} 的最佳参数组合:")
    print(f"学习率 (learning_rate): {params[0]}")
    print(f"Dropout率 (dropout_rate): {params[1]}")
    print(f"L2正则化 (l2_reg): {params[2]}")
    print(f"注意力头数 (num_heads): {params[3]}")
    print(f"键维度 (key_dim): {params[4]}")
    print(f"测试集准确率: {results['accuracy']:.4f}")
    print(f"测试集F1分数: {results['f1']:.4f}")