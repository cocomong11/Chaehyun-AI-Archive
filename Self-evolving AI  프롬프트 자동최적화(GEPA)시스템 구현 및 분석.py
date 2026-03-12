import os
import requests
import time
import csv
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor

load_dotenv()

API_KEY = os.getenv("AI_API_KEY")
URL = "https://factchat-cloud.mindlogic.ai/v1/api/google/models/generate-content"
HEADERS = {"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"}
MODEL = "gemini-2.5-flash"

def ask_llm(prompt, retries=3):
    data = {"model": MODEL, "contents": [{"parts": [{"text": prompt}]}]}
    for attempt in range(retries):
        try:
            response = requests.post(URL, headers=HEADERS, json=data, timeout=30) # 타임아웃 설정
            response.raise_for_status()
            result = response.json()
            return result["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception:
            if attempt < retries - 1: time.sleep(1)
            else: return ""

dataset = [
    {"task": "math", "question": "A 기계 3대와 B 기계 2대를 가동하면 1시간에 160개를 생산한다. A의 효율이 25% 향상되고 B의 효율이 20% 감소했을 때, A 4대와 B 5대를 가동하면 1시간에 280개를 생산한다. 수정 전 A 기계 1대의 생산량은?", "answer": "40"},
    {"task": "logic", "question": "전제 1: 모든 전략가는 체스 플레이어이다. 전제 2: 어떤 체스 플레이어도 운에 의존하지 않는다. 전제 3: 일부 전략가는 도박사이다. 결론: '일부 도박사는 운에 의존하지 않는다.' 이 결론은 반드시 참인가, 거짓인가?", "answer": "거짓"},
    {"task": "counterfactual", "question": "식물 X는 햇빛과 적절한 습도가 모두 있어야만 꽃을 피운다. 적절한 습도는 비가 온 다음 날에만 유지된다. 현재 식물 X가 꽃을 피웠다. '어제 비가 왔다'는 결론은 반드시 참인가? (예/아니오)", "answer": "예"},
    {"task": "multi", "question": "상대성 이론을 발표한 과학자의 출생 국가에서 1919년에 설립되어 현대 디자인의 근간이 된 학교의 이름은 무엇인가?", "answer": "바우하우스"}
]

initial_prompts = [
    "문제를 단계별로 분석하라. 조건을 나열하고 수식이나 논리 구조를 작성하라. 최종 답은 마지막 줄에 단독으로 작성하라.",
    "문제를 구조적으로 분해하고 변수 관계를 정의하라. 가설을 세우고 모순을 점검하라. 반례를 검토한 후 답을 작성하라.",
    "(1) 정보 추출 (2) 관계 정식화 (3) 단계적 전개 (4) 자기 검증. 마지막 줄에 최종 답만 제시하라."
]

# 개별 문제를 병렬로 풀기 위한 함수
def evaluate_item(prompt, item):
    full_prompt = f"{prompt}\n\n질문:\n{item['question']}"
    response = ask_llm(full_prompt)
    last_line = response.strip().split("\n")[-1]
    correct = 1 if item["answer"] in last_line else 0
    return {"task": item["task"], "expected": item["answer"], "response": response, "correct": correct}

def run_candidate(prompt):
    # 각 문제를 병렬로 실행
    with ThreadPoolExecutor(max_workers=len(dataset)) as executor:
        traces = list(executor.map(lambda item: evaluate_item(prompt, item), dataset))
    
    scores = {}
    for t in traces:
        scores[t["task"]] = scores.get(t["task"], 0) + t["correct"]
    
    return scores, traces

def reflect(traces):
    failed = [t for t in traces if t["correct"] == 0]
    if not failed: return ""
    reflection_prompt = f"다음 실패 사례를 분석하여 추론 전략 지침을 2개 작성하라:\n{failed}"
    return ask_llm(reflection_prompt)

# 프롬프트 후보 하나를 통째로 평가/반성/변이 시키는 병렬 유닛
def process_candidate(prompt):
    scores, traces = run_candidate(prompt)
    reflection = reflect(traces)
    new_prompt = f"{prompt}\n\n[추가 지침]\n{reflection}" if reflection else prompt
    return {"prompt": new_prompt, "scores": scores, "avg": sum(scores.values()) / len(scores), "traces": traces}

def pareto_selection(candidates, max_pop=3):
    pareto = []
    for c in candidates:
        dominated = False
        for other in candidates:
            if all(other["scores"].get(t, 0) >= c["scores"].get(t, 0) for t in c["scores"]) and \
            any(other["scores"].get(t, 0) > c["scores"].get(t, 0) for t in c["scores"]):
                dominated = True
                break
        if not dominated: pareto.append(c)
    return sorted(pareto, key=lambda x: sum(x["scores"].values()), reverse=True)[:max_pop]

def run_gepa(generations=3):
    population = initial_prompts
    history = []

    for gen in range(generations):
        start_time = time.time()
        print(f"Gen {gen+1} Running Parallelly...")
        # 세대 내의 후보들을 병렬로 처리
        with ThreadPoolExecutor(max_workers=len(population)) as executor:
            candidates = list(executor.map(process_candidate, population))

        gen_stats = {"generation": gen + 1, "average": sum(c["avg"] for c in candidates) / len(candidates)}
        for task in ["math", "logic", "counterfactual", "multi"]:
            gen_stats[task] = sum(c["scores"].get(task, 0) for c in candidates) / len(candidates)
        history.append(gen_stats)
        population = [c["prompt"] for c in pareto_selection(candidates)]
        print(f"Gen {gen+1} Completed in {time.time() - start_time:.2f}s")

    return population, history

def save_history_csv(history, filename="gepa_results.csv"):
    if not history: return
    keys = history[0].keys()
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)

def plot_results(history):
    gens = [h["generation"] for h in history]
    tasks = ["math", "logic", "counterfactual", "multi"]
    colors = ['r', 'g', 'b', 'c']
    markers = ['o', 's', '^', 'D']
    
    plt.figure(figsize=(9, 6)) 
    
    for i, (task, color, marker) in enumerate(zip(tasks, colors, markers)):
        offset = (i - 1.5) * 0.015 
        vals = [h.get(task, 0) + offset for h in history] 
        
        plt.plot(gens, vals, marker=marker, linestyle='--', color=color, label=task, alpha=0.7, linewidth=2)

    avgs = [h["average"] for h in history]
    plt.plot(gens, avgs, marker='*', linestyle='-', color='k', label='Average', linewidth=3, markersize=12)
    plt.xticks(gens)
    plt.ylim(-0.1, 1.1)
    plt.title("GEPA Evolution Results (Jitter Applied)", fontsize=14, fontweight='bold')
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=10) 
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout() 
    plt.savefig("gepa_evolution_fixed.png")
    plt.close()

if __name__ == "__main__":
    final_prompts, history = run_gepa(3)
    save_history_csv(history)
    plot_results(history)
    for i, p in enumerate(final_prompts):
        print(f"\n--- Result Strategy {i+1} ---\n{p}")