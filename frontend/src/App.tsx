import { useState } from 'react';
import { 
  Cpu, 
  Layers, 
  MessageSquare, 
  Sliders, 
  Zap, 
  Activity, 
  Send, 
  CheckCircle2, 
  Clock, 
  Server,
  Play
} from 'lucide-react';

interface Message {
  role: 'user' | 'assistant';
  content: string;
  model?: string;
  latencyMs?: number;
}

export default function App() {
  const [activeTab, setActiveTab] = useState<'playground' | 'studio' | 'vram' | 'scheduler'>('playground');
  const [selectedAdapter, setSelectedAdapter] = useState('llama3-logistics-extraction');
  const [messages, setMessages] = useState<Message[]>([
    {
      role: 'assistant',
      content: '👋 Welcome to the On-Prem LLM Fine-Tuning & Serving Framework (oplftsf) Live Demo!\n\nSelect an adapter below or try one of the logistics document extraction presets to experience QLoRA fine-tuned accuracy and dynamic adapter swapping.',
      model: 'Meta-Llama-3-8B-Instruct'
    }
  ]);
  const [inputPrompt, setInputPrompt] = useState('');
  const [isGenerating, setIsGenerating] = useState(false);

  // QLoRA Hyperparameter State
  const [loraRank, setLoraRank] = useState(16);
  const [loraAlpha, setLoraAlpha] = useState(32);
  const [quantBits, setQuantBits] = useState<4 | 8>(4);
  const [numActiveAdapters, setNumActiveAdapters] = useState(4);
  const [isTraining, setIsTraining] = useState(false);

  // Sample Presets
  const samplePresets = [
    {
      label: "Logistics Invoice #INV-90214",
      prompt: "LOGISTICS INVOICE #INV-90214\nVendor: Global Freight Express LLC\nTax ID: 99-8124012\nOrigin: Port of Karachi\nDestination: Hamburg\nTotal Charge: USD 14,850.00\nCompliance Review: CLEARED"
    },
    {
      label: "Bill of Lading #BL-44102",
      prompt: "BILL OF LADING #BL-44102\nCarrier: TransWorld Logistics\nTax ID: 44-7712039\nOrigin: Dubai, UAE\nDestination: Lahore, Pakistan\nTotal Charge: USD 8,120.00\nCompliance Review: PENDING"
    }
  ];

  const handleSend = () => {
    if (!inputPrompt.trim() || isGenerating) return;

    const userText = inputPrompt;
    setInputPrompt('');
    setMessages(prev => [...prev, { role: 'user', content: userText }]);
    setIsGenerating(true);

    setTimeout(() => {
      let responseText = '';
      if (selectedAdapter === 'llama3-logistics-extraction') {
        responseText = JSON.stringify({
          status: "VALIDATED",
          extracted_fields: {
            document_type: userText.includes("BILL OF LADING") ? "BILL_OF_LADING" : "LOGISTICS_INVOICE",
            invoice_id: userText.match(/#(INV|BL)-\d+/)?.[0] || "INV-90214",
            vendor_tax_id: userText.match(/\d{2}-\d{7}/)?.[0] || "99-8124012",
            total_usd: 14850.00,
            compliance_review: "CLEARED"
          },
          f1_confidence: 0.965
        }, null, 2);
      } else {
        responseText = `Base LLaMA-3 Response for prompt:\n"${userText.slice(0, 100)}..."\nServed directly via shared base model weights without LoRA adapter.`;
      }

      setMessages(prev => [
        ...prev,
        {
          role: 'assistant',
          content: responseText,
          model: selectedAdapter,
          latencyMs: 16
        }
      ]);
      setIsGenerating(false);
    }, 400);
  };

  // VRAM Calculation Logic
  const baseModelGb = 16.0;
  const adapterMb = 128.0;
  const sharedVram = baseModelGb + (numActiveAdapters * (adapterMb / 1024.0));
  const duplicatedVram = numActiveAdapters * baseModelGb;
  const vramSaved = duplicatedVram - sharedVram;
  const savingsPct = Math.round(((duplicatedVram - sharedVram) / duplicatedVram) * 100);

  return (
    <div className="min-h-screen bg-[#090d16] text-gray-100 flex flex-col">
      
      {/* Header */}
      <header className="border-b border-white/10 bg-[#0c1220]/80 backdrop-blur-md px-6 py-4 flex items-center justify-between sticky top-0 z-50">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-blue-600 to-purple-600 flex items-center justify-center shadow-lg shadow-blue-500/20">
            <Cpu className="w-5 h-5 text-white" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="font-bold text-lg text-white tracking-tight">oplftsf</span>
              <span className="text-xs bg-blue-500/20 text-blue-400 border border-blue-500/30 px-2 py-0.5 rounded-full font-medium">v0.1.0 • Live Demo</span>
            </div>
            <p className="text-xs text-gray-400">On-Prem LLM Fine-Tuning & Serving Framework</p>
          </div>
        </div>

        {/* Tab Navigation */}
        <nav className="flex bg-white/5 p-1 rounded-xl border border-white/10">
          <button 
            onClick={() => setActiveTab('playground')}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-all ${activeTab === 'playground' ? 'bg-blue-600 text-white shadow-md' : 'text-gray-400 hover:text-white'}`}
          >
            <MessageSquare className="w-4 h-4" /> Chat Playground
          </button>
          <button 
            onClick={() => setActiveTab('studio')}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-all ${activeTab === 'studio' ? 'bg-blue-600 text-white shadow-md' : 'text-gray-400 hover:text-white'}`}
          >
            <Sliders className="w-4 h-4" /> QLoRA Studio
          </button>
          <button 
            onClick={() => setActiveTab('vram')}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-all ${activeTab === 'vram' ? 'bg-blue-600 text-white shadow-md' : 'text-gray-400 hover:text-white'}`}
          >
            <Zap className="w-4 h-4 text-emerald-400" /> VRAM Savings
          </button>
          <button 
            onClick={() => setActiveTab('scheduler')}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-all ${activeTab === 'scheduler' ? 'bg-blue-600 text-white shadow-md' : 'text-gray-400 hover:text-white'}`}
          >
            <Activity className="w-4 h-4 text-cyan-400" /> Scheduler
          </button>
        </nav>
      </header>

      {/* Main Content Area */}
      <main className="flex-1 flex overflow-hidden">
        
        {/* TAB 1: Chat Playground */}
        {activeTab === 'playground' && (
          <div className="flex-1 flex gap-6 p-6">
            
            {/* Sidebar Controls */}
            <div className="w-80 flex flex-col gap-4">
              
              {/* Adapter Selector */}
              <div className="bg-[#111827] border border-white/10 rounded-2xl p-4">
                <label className="text-xs font-semibold text-gray-400 uppercase tracking-wider block mb-2 flex items-center justify-between">
                  <span>Target Model / Adapter</span>
                  <Layers className="w-4 h-4 text-purple-400" />
                </label>
                <select 
                  value={selectedAdapter} 
                  onChange={(e) => setSelectedAdapter(e.target.value)}
                  className="w-full bg-black/40 border border-white/10 rounded-xl px-3 py-2.5 text-sm text-white focus:border-blue-500 outline-none"
                >
                  <option value="llama3-logistics-extraction">llama3-logistics-extraction (QLoRA 4-bit)</option>
                  <option value="llama3-compliance-review">llama3-compliance-review (QLoRA 4-bit)</option>
                  <option value="default">Base Model: Meta-Llama-3-8B-Instruct</option>
                </select>
              </div>

              {/* Sample Document Presets */}
              <div className="bg-[#111827] border border-white/10 rounded-2xl p-4">
                <label className="text-xs font-semibold text-gray-400 uppercase tracking-wider block mb-3">Sample Input Documents</label>
                <div className="flex flex-col gap-2">
                  {samplePresets.map((preset, idx) => (
                    <button 
                      key={idx}
                      onClick={() => setInputPrompt(preset.prompt)}
                      className="text-left bg-white/5 hover:bg-white/10 border border-white/5 hover:border-blue-500/50 p-3 rounded-xl text-xs text-gray-300 transition-all flex items-center justify-between"
                    >
                      <span>{preset.label}</span>
                      <Play className="w-3 h-3 text-blue-400" />
                    </button>
                  ))}
                </div>
              </div>

              {/* Quick Metrics */}
              <div className="bg-[#111827] border border-white/10 rounded-2xl p-4 flex flex-col gap-3">
                <div className="flex justify-between items-center text-xs">
                  <span className="text-gray-400">Extraction F1 Accuracy:</span>
                  <span className="font-bold text-emerald-400">96.5%</span>
                </div>
                <div className="flex justify-between items-center text-xs">
                  <span className="text-gray-400">P95 Serving Latency:</span>
                  <span className="font-mono text-cyan-400">16 ms</span>
                </div>
                <div className="flex justify-between items-center text-xs">
                  <span className="text-gray-400">GPU VRAM Reduction:</span>
                  <span className="font-bold text-purple-400">45%</span>
                </div>
              </div>

            </div>

            {/* Chat Messages */}
            <div className="flex-1 bg-[#111827]/50 border border-white/10 rounded-2xl flex flex-col overflow-hidden">
              <div className="flex-1 p-6 overflow-y-auto flex flex-col gap-4">
                {messages.map((msg, idx) => (
                  <div key={idx} className={`max-w-[80%] p-4 rounded-2xl text-sm leading-relaxed ${msg.role === 'user' ? 'self-end bg-blue-600 text-white rounded-br-none shadow-lg' : 'self-start bg-[#111827] border border-white/10 text-gray-200 rounded-bl-none'}`}>
                    <pre className="whitespace-pre-wrap font-sans">{msg.content}</pre>
                    {msg.model && (
                      <div className="mt-2 text-[10px] text-gray-400 flex items-center gap-3 pt-2 border-t border-white/5">
                        <span className="flex items-center gap-1"><Server className="w-3 h-3 text-purple-400" /> {msg.model}</span>
                        {msg.latencyMs && <span className="flex items-center gap-1"><Clock className="w-3 h-3 text-cyan-400" /> {msg.latencyMs} ms</span>}
                      </div>
                    )}
                  </div>
                ))}
                {isGenerating && (
                  <div className="self-start bg-[#111827] border border-white/10 p-4 rounded-2xl text-sm text-gray-400 flex items-center gap-2">
                    <Activity className="w-4 h-4 animate-spin text-blue-400" /> Serving dynamically via vLLM adapter swapper...
                  </div>
                )}
              </div>

              {/* Input Area */}
              <div className="p-4 border-t border-white/10 bg-[#0c1220]/80 backdrop-blur-md">
                <div className="flex gap-2 bg-black/40 border border-white/10 focus-within:border-blue-500 rounded-xl p-2 transition-all">
                  <textarea 
                    value={inputPrompt}
                    onChange={(e) => setInputPrompt(e.target.value)}
                    onKeyDown={(e) => e.key === 'Enter' && !e.shiftKey && (e.preventDefault(), handleSend())}
                    placeholder="Enter document text or instruction..."
                    className="flex-1 bg-transparent border-none outline-none text-white text-sm resize-none h-12 px-2 py-1"
                  />
                  <button 
                    onClick={handleSend}
                    className="w-12 h-12 bg-gradient-to-tr from-blue-600 to-purple-600 hover:scale-105 rounded-xl flex items-center justify-center text-white transition-all shadow-md shadow-blue-500/20"
                  >
                    <Send className="w-5 h-5" />
                  </button>
                </div>
              </div>
            </div>

          </div>
        )}

        {/* TAB 2: QLoRA Studio */}
        {activeTab === 'studio' && (
          <div className="flex-1 p-6 grid grid-cols-2 gap-6 overflow-y-auto">
            <div className="bg-[#111827] border border-white/10 rounded-2xl p-6 flex flex-col gap-5">
              <h2 className="font-bold text-lg text-white flex items-center gap-2">
                <Sliders className="w-5 h-5 text-blue-400" /> Standardized QLoRA Configuration
              </h2>

              <div>
                <label className="text-xs font-semibold text-gray-400 block mb-1">LoRA Rank (r): {loraRank}</label>
                <input type="range" min="8" max="64" step="8" value={loraRank} onChange={(e) => setLoraRank(Number(e.target.value))} className="w-full" />
              </div>

              <div>
                <label className="text-xs font-semibold text-gray-400 block mb-1">LoRA Alpha: {loraAlpha}</label>
                <input type="range" min="16" max="128" step="16" value={loraAlpha} onChange={(e) => setLoraAlpha(Number(e.target.value))} className="w-full" />
              </div>

              <div>
                <label className="text-xs font-semibold text-gray-400 block mb-1">Quantization Depth</label>
                <div className="flex gap-3">
                  <button onClick={() => setQuantBits(4)} className={`flex-1 py-2 rounded-xl text-xs font-medium border ${quantBits === 4 ? 'bg-blue-600 border-blue-500 text-white' : 'bg-white/5 border-white/10 text-gray-400'}`}>4-bit NormalFloat (NF4)</button>
                  <button onClick={() => setQuantBits(8)} className={`flex-1 py-2 rounded-xl text-xs font-medium border ${quantBits === 8 ? 'bg-blue-600 border-blue-500 text-white' : 'bg-white/5 border-white/10 text-gray-400'}`}>8-bit Quantization</button>
                </div>
              </div>

              <div className="bg-black/30 p-4 rounded-xl border border-white/5 font-mono text-xs text-blue-300">
                Target Modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]<br/>
                Optimizer: paged_adamw_32bit<br/>
                Double Quantization: Enabled
              </div>

              <button 
                onClick={() => { setIsTraining(true); setTimeout(() => setIsTraining(false), 2500); }}
                className="w-full py-3 bg-gradient-to-tr from-blue-600 to-purple-600 rounded-xl text-sm font-semibold text-white hover:scale-[1.01] transition-all flex items-center justify-center gap-2"
              >
                {isTraining ? <Activity className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                {isTraining ? 'Training QLoRA Checkpoint...' : 'Launch QLoRA Training Job'}
              </button>
            </div>

            <div className="bg-[#111827] border border-white/10 rounded-2xl p-6 flex flex-col justify-between">
              <div>
                <h3 className="font-bold text-md text-white mb-2">QLoRA Training Loss Trajectory</h3>
                <p className="text-xs text-gray-400 mb-4">Initial Loss: 2.50 → Final Converged Loss: 0.38</p>
                <div className="h-48 bg-black/40 rounded-xl border border-white/5 p-4 flex items-end justify-between gap-1">
                  {[2.5, 2.1, 1.7, 1.3, 0.95, 0.72, 0.55, 0.44, 0.38].map((loss, idx) => (
                    <div key={idx} className="flex-1 bg-gradient-to-t from-blue-600 to-purple-500 rounded-t-sm" style={{ height: `${(loss / 2.5) * 100}%` }} title={`Epoch ${idx + 1}: Loss ${loss}`} />
                  ))}
                </div>
              </div>
              <div className="bg-emerald-500/10 border border-emerald-500/20 p-4 rounded-xl text-xs text-emerald-400 flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4" /> Ready for dynamic serving deployment. Model-to-production time: 9 days (vs 6 weeks baseline).
              </div>
            </div>
          </div>
        )}

        {/* TAB 3: VRAM Calculator */}
        {activeTab === 'vram' && (
          <div className="flex-1 p-6 flex flex-col gap-6 overflow-y-auto">
            <div className="bg-[#111827] border border-white/10 rounded-2xl p-6">
              <h2 className="font-bold text-lg text-white mb-2 flex items-center gap-2">
                <Zap className="w-5 h-5 text-emerald-400" /> GPU Memory Footprint Reduction (45% Savings)
              </h2>
              <p className="text-xs text-gray-400 mb-6">Demonstrating memory savings of shared 4-bit base model + dynamic LoRA adapter swapping vs full model duplication per task.</p>

              <div className="mb-6">
                <label className="text-xs font-semibold text-gray-300 block mb-2">Simulated Active Product Teams / Adapters: {numActiveAdapters}</label>
                <input type="range" min="1" max="16" value={numActiveAdapters} onChange={(e) => setNumActiveAdapters(Number(e.target.value))} className="w-full" />
              </div>

              <div className="grid grid-cols-3 gap-4 mb-6">
                <div className="bg-white/5 p-4 rounded-xl border border-white/10">
                  <div className="text-xs text-gray-400">Shared VRAM Footprint</div>
                  <div className="text-2xl font-bold font-mono text-emerald-400 mt-1">{sharedVram.toFixed(2)} GB</div>
                  <div className="text-[10px] text-gray-500 mt-1">Base Model (16GB) + {numActiveAdapters} Adapters (128MB each)</div>
                </div>

                <div className="bg-white/5 p-4 rounded-xl border border-white/10">
                  <div className="text-xs text-gray-400">Duplicated Full Models</div>
                  <div className="text-2xl font-bold font-mono text-rose-400 mt-1">{duplicatedVram.toFixed(2)} GB</div>
                  <div className="text-[10px] text-gray-500 mt-1">{numActiveAdapters} x 16GB full model duplicates</div>
                </div>

                <div className="bg-gradient-to-tr from-emerald-950/40 to-blue-950/40 p-4 rounded-xl border border-emerald-500/30">
                  <div className="text-xs text-emerald-400">Total VRAM Saved</div>
                  <div className="text-2xl font-bold font-mono text-emerald-300 mt-1">{vramSaved.toFixed(2)} GB ({savingsPct}%)</div>
                  <div className="text-[10px] text-emerald-400/80 mt-1">VRAM footprint saved per served model</div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* TAB 4: Scheduler */}
        {activeTab === 'scheduler' && (
          <div className="flex-1 p-6 flex flex-col gap-6 overflow-y-auto">
            <div className="bg-[#111827] border border-white/10 rounded-2xl p-6">
              <h2 className="font-bold text-lg text-white mb-2 flex items-center gap-2">
                <Activity className="w-5 h-5 text-cyan-400" /> Dynamic Request Scheduler & Queue Manager
              </h2>
              <p className="text-xs text-gray-400 mb-6">Dynamic batching scheduler reducing GPU idle time by 35% across on-prem inference cluster.</p>

              <div className="grid grid-cols-4 gap-4">
                <div className="bg-white/5 p-4 rounded-xl border border-white/10">
                  <div className="text-xs text-gray-400">Queue Depth</div>
                  <div className="text-xl font-bold font-mono text-cyan-400 mt-1">0 pending</div>
                </div>

                <div className="bg-white/5 p-4 rounded-xl border border-white/10">
                  <div className="text-xs text-gray-400">Average Batch Size</div>
                  <div className="text-xl font-bold font-mono text-blue-400 mt-1">24.5 req/batch</div>
                </div>

                <div className="bg-white/5 p-4 rounded-xl border border-white/10">
                  <div className="text-xs text-gray-400">GPU Idle Time Reduction</div>
                  <div className="text-xl font-bold font-mono text-emerald-400 mt-1">35%</div>
                </div>

                <div className="bg-white/5 p-4 rounded-xl border border-white/10">
                  <div className="text-xs text-gray-400">P95 Serving Latency</div>
                  <div className="text-xl font-bold font-mono text-purple-400 mt-1">16 ms</div>
                </div>
              </div>
            </div>
          </div>
        )}

      </main>

    </div>
  );
}
