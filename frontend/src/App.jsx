import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { 
  Send, 
  Smile, 
  Frown, 
  Loader2, 
  BarChart3, 
  Info, 
  MessageSquareText, 
  CheckCircle2, 
  AlertCircle,
  Clock,
  Tags,
  MapPin
} from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import './App.css';

function App() {
  const [text, setText] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handlePredict = async () => {
    if (!text.trim()) return;
    
    setLoading(true);
    setError(null);
    try {
      const response = await axios.post('http://localhost:8000/predict', { text });
      setResult(response.data);
    } catch (err) {
      setError('Kết nối thất bại. Vui lòng kiểm tra lại server backend.');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen w-full bg-[#f8fafc] text-slate-800 font-sans">
      <nav className="border-b border-slate-200 bg-white sticky top-0 z-10 shadow-sm">
        <div className="max-w-6xl mx-auto px-6 h-16 flex items-center">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 bg-slate-900 rounded-lg flex items-center justify-center">
              <BarChart3 className="w-5 h-5 text-white" />
            </div>
            <span className="font-bold text-lg tracking-tight text-slate-900">Sentiment Analytics Pro</span>
          </div>
        </div>
      </nav>

      <main className="max-w-6xl mx-auto px-6 py-12">
        <div className="flex flex-col lg:flex-row gap-10">
          
          {/* LEFT: Input and Deep Analysis */}
          <div className="flex-1 space-y-8">
            <section>
              <h1 className="text-2xl font-bold text-slate-900 mb-2">Phân tích văn bản</h1>
              <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
                <textarea
                  className="w-full h-48 p-5 text-slate-700 placeholder:text-slate-400 focus:outline-none resize-none bg-transparent"
                  placeholder="Dán hoặc nhập bình luận khách hàng..."
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                />
                <div className="bg-slate-50 border-t border-slate-200 px-5 py-3 flex justify-between items-center">
                  <span className="text-xs text-slate-400 font-medium">{text.length} ký tự</span>
                  <button
                    onClick={handlePredict}
                    disabled={loading || !text.trim()}
                    className="flex items-center gap-2 bg-slate-900 hover:bg-slate-800 disabled:bg-slate-200 text-white text-sm font-semibold py-2 px-5 rounded-lg transition-all"
                  >
                    {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
                    Phân tích
                  </button>
                </div>
              </div>
            </section>

            {/* Deep Analysis (POS Tags) */}
            <AnimatePresence>
              {result && (
                <motion.section initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
                  <h3 className="flex items-center gap-2 text-sm font-bold text-slate-400 uppercase tracking-widest mb-4">
                    <Tags className="w-4 h-4" /> Cấu trúc ngữ pháp (POS Tagging)
                  </h3>
                  <div className="flex flex-wrap gap-2 p-5 bg-white border border-slate-200 rounded-xl">
                    {result.pos_tags.map((item, idx) => (
                      <div key={idx} className="flex flex-col items-center p-2 bg-slate-50 border border-slate-100 rounded-md">
                        <span className="text-xs font-bold text-slate-900">{item.word}</span>
                        <span className="text-[9px] text-indigo-500 font-mono uppercase">{item.tag}</span>
                      </div>
                    ))}
                  </div>
                </motion.section>
              )}
            </AnimatePresence>
          </div>

          {/* RIGHT: Results and Entities */}
          <div className="w-full lg:w-96 space-y-6">
            <h2 className="text-sm font-bold text-slate-400 uppercase tracking-widest mt-2">Báo cáo chi tiết</h2>
            
            <AnimatePresence mode="wait">
              {result ? (
                <motion.div key="result" initial={{ opacity: 0, scale: 0.98 }} animate={{ opacity: 1, scale: 1 }} className="space-y-6">
                  {/* Sentiment Summary */}
                  <div className={`p-6 rounded-xl border-2 transition-colors ${
                    result.is_positive ? 'bg-emerald-50 border-emerald-100' : 'bg-rose-50 border-rose-100'
                  }`}>
                    <div className="flex items-center gap-3 mb-6">
                      {result.is_positive ? <CheckCircle2 className="w-8 h-8 text-emerald-600" /> : <Frown className="w-8 h-8 text-rose-600" />}
                      <div>
                        <p className="text-[10px] font-bold text-slate-400 uppercase">Kết luận</p>
                        <p className={`text-xl font-bold ${result.is_positive ? 'text-emerald-700' : 'text-rose-700'}`}>{result.sentiment}</p>
                      </div>
                    </div>
                    <div className="space-y-2">
                      <div className="flex justify-between text-xs font-bold text-slate-600">
                        <span>Độ tin cậy</span>
                        <span>{(result.confidence * 100).toFixed(1)}%</span>
                      </div>
                      <div className="w-full bg-slate-200/50 h-1.5 rounded-full overflow-hidden">
                        <motion.div initial={{ width: 0 }} animate={{ width: `${result.confidence * 100}%` }} className={`h-full ${result.is_positive ? 'bg-emerald-500' : 'bg-rose-500'}`} />
                      </div>
                    </div>
                  </div>

                  {/* Entities (NER) */}
                  <div className="bg-white border border-slate-200 p-6 rounded-xl">
                    <h4 className="flex items-center gap-2 text-xs font-bold text-slate-900 mb-4 uppercase">
                      <MapPin className="w-4 h-4 text-indigo-500" /> Thực thể nhận diện (NER)
                    </h4>
                    {result.entities.length > 0 ? (
                      <div className="space-y-2">
                        {result.entities.map((ent, idx) => (
                          <div key={idx} className="flex justify-between items-center p-2 bg-indigo-50/50 rounded-lg border border-indigo-100/50">
                            <span className="text-xs font-bold text-slate-700">{ent.word}</span>
                            <span className="text-[9px] bg-indigo-500 text-white px-2 py-0.5 rounded uppercase font-mono">{ent.tag}</span>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <p className="text-[10px] text-slate-400 italic">Không tìm thấy thực thể riêng lẻ.</p>
                    )}
                  </div>

                  <div className="bg-slate-900 text-white p-6 rounded-xl">
                    <div className="flex justify-between items-center">
                      <span className="text-xs text-slate-400">Accuracy Score</span>
                      <span className="text-xl font-bold text-white">91.0%</span>
                    </div>
                  </div>
                </motion.div>
              ) : (
                <div className="h-60 border-2 border-dashed border-slate-200 rounded-xl flex flex-col items-center justify-center text-slate-300 p-10 text-center">
                  <MessageSquareText className="w-10 h-10 mb-2 opacity-20" />
                  <p className="text-xs">Sẵn sàng phân tích dữ liệu</p>
                </div>
              )}
            </AnimatePresence>
          </div>
        </div>
      </main>

      <footer className="max-w-6xl mx-auto px-6 py-10 border-t border-slate-200 mt-12 flex justify-between items-center text-slate-400 text-[10px] font-bold uppercase tracking-widest">
        <p>© 2024 NLP Professional Sentiment Analysis System</p>
        <span className="flex items-center gap-1"><Clock className="w-3 h-3" /> Processing Engine: V3.1.0</span>
      </footer>
    </div>
  );
}

export default App;
