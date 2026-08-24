import json
import os
import matplotlib.pyplot as plt
import numpy as np

def load_results(filepath):
    if not os.path.exists(filepath):
        return None
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def main():
    baseline_path = "data/eval_results_baseline.json"
    finetuned_path = "data/eval_results_finetuned.json"
    
    res_base = load_results(baseline_path)
    res_fine = load_results(finetuned_path)
    
    if not res_base and not res_fine:
        print("❌ Chưa có file kết quả đánh giá nào trong data/. Hãy chạy step4 trước!")
        return
        
    models = []
    recall = []
    ndcg = []
    
    if res_base:
        models.append("Baseline (ColPali v1.2)")
        recall.append(res_base.get("Recall@5", 0))
        ndcg.append(res_base.get("nDCG@5", 0))
        
    if res_fine:
        models.append("Fine-tuned (Dược Thư)")
        recall.append(res_fine.get("Recall@5", 0))
        ndcg.append(res_fine.get("nDCG@5", 0))
        
    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 6))
    rects1 = ax.bar(x - width/2, recall, width, label='Recall@5', color='#4C72B0')
    rects2 = ax.bar(x + width/2, ndcg, width, label='nDCG@5', color='#DD8452')

    ax.set_ylabel('Điểm số (%)')
    ax.set_title('So sánh Hiệu suất Truy xuất: Baseline vs Fine-tuned')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(loc='upper left')
    ax.set_ylim(0, 110)

    # Thêm số liệu trên đầu cột
    for rects in [rects1, rects2]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    out_path = "data/evaluation_chart.png"
    plt.savefig(out_path, dpi=300)
    print(f"✅ Đã vẽ và lưu biểu đồ so sánh tại: {out_path}")
    plt.show()

if __name__ == "__main__":
    main()
