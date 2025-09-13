// AI Financial Tool — Single-file React app
// Filename: AiFinanceApp.jsx
// Description: Full single-file React component that implements an AI-powered personal finance web app with
// automated expense categorization, predictive spending analysis, goal tracking, and budget alerts.
// Technologies used: React (functional components + hooks), Tailwind CSS for styling, recharts for charts,
// simple in-browser ML (keyword-based + tiny Naive Bayes style classifier), localStorage for persistence.
// How to run:
// 1. Create a new Vite React app: `npm create vite@latest ai-finance -- --template react` or use CRA.
// 2. Install dependencies: `npm install tailwindcss@latest postcss autoprefixer recharts`.
// 3. Add Tailwind setup per Tailwind docs (or use CDN for quick test).
// 4. Put this file in src/components/AiFinanceApp.jsx and import it in App.jsx: `import AiFinanceApp from './components/AiFinanceApp'`.
// 5. Start dev server: `npm run dev`.

import React, { useState, useEffect, useMemo } from 'react';
import { LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid, BarChart, Bar, ResponsiveContainer, PieChart, Pie, Cell } from 'recharts';

// ---------- Utilities & simple ML ----------

// sampleCategories dataset for keyword matching and training the naive Bayes-like classifier
const SAMPLE_CATEGORIES = [
  { cat: 'Groceries', keywords: ['grocery', 'supermarket', 'walmart', 'bigbasket', 'aldi', 'sainsbury', 'trader joe', 'food store', 'market'] },
  { cat: 'Dining', keywords: ['restaurant', 'cafe', 'café', 'dinner', 'lunch', 'uber eats', 'zomato', 'swiggy', 'dominos'] },
  { cat: 'Transport', keywords: ['uber', 'lyft', 'taxi', 'bus', 'train', 'metro', 'fuel', 'petrol', 'gas station'] },
  { cat: 'Utilities', keywords: ['electric', 'water', 'internet', 'wifi', 'mobile bill', 'power', 'utility'] },
  { cat: 'Rent', keywords: ['rent', 'apartment', 'lease', 'housing'] },
  { cat: 'Entertainment', keywords: ['netflix', 'spotify', 'movie', 'cinema', 'concert'] },
  { cat: 'Healthcare', keywords: ['pharmacy', 'hospital', 'clinic', 'doctor', 'medicine'] },
  { cat: 'Shopping', keywords: ['amazon', 'mall', 'clothes', 'shirt', 'shoes', 'store'] },
  { cat: 'Others', keywords: [] }
];

// simple keyword-based categorizer
function keywordCategorize(description) {
  const text = (description || '').toLowerCase();
  for (const { cat, keywords } of SAMPLE_CATEGORIES) {
    for (const kw of keywords) {
      if (text.includes(kw)) return cat;
    }
  }
  return null;
}

// tiny "trainer" that produces word->category counts (naive Bayes style)
function trainSimpleClassifier(samples) {
  // samples: [{desc, cat}, ...]
  const vocab = {};
  const catCounts = {};

  for (const s of samples) {
    const c = s.cat;
    catCounts[c] = (catCounts[c] || 0) + 1;
    const words = (s.desc || '').toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
    for (const w of words) {
      vocab[w] = vocab[w] || {};
      vocab[w][c] = (vocab[w][c] || 0) + 1;
    }
  }

  return { vocab, catCounts, total: samples.length };
}

function predictCategoryClassifier(trained, desc) {
  if (!trained) return null;
  const words = (desc || '').toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
  const scores = {};
  const cats = Object.keys(trained.catCounts);
  for (const c of cats) scores[c] = Math.log((trained.catCounts[c] || 1) + 1);
  for (const w of words) {
    const entry = trained.vocab[w] || {};
    for (const c of cats) {
      scores[c] += Math.log((entry[c] || 0) + 1);
    }
  }
  const best = cats.reduce((a, b) => (scores[a] > scores[b] ? a : b), cats[0]);
  return best;
}

// simple linear regression forecast on monthly totals
function linearRegressionForecast(historyPoints, monthsForward = 6) {
  // historyPoints: [{x: 0, y: amount}, ...] where x is month index
  if (historyPoints.length === 0) return [];
  const n = historyPoints.length;
  const xs = historyPoints.map((p) => p.x);
  const ys = historyPoints.map((p) => p.y);
  const xMean = xs.reduce((a, b) => a + b, 0) / n;
  const yMean = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i] - xMean) * (ys[i] - yMean);
    den += (xs[i] - xMean) * (xs[i] - xMean);
  }
  const slope = den === 0 ? 0 : num / den;
  const intercept = yMean - slope * xMean;
  const lastX = Math.max(...xs);
  const forecast = [];
  for (let m = 1; m <= monthsForward; m++) {
    const x = lastX + m;
    const y = intercept + slope * x;
    forecast.push({ x, y: Math.max(0, y) });
  }
  return forecast;
}

// utility: format currency
function fmt(amount) {
  return amount.toLocaleString(undefined, { style: 'currency', currency: 'USD', maximumFractionDigits: 2 });
}

// ---------- Main Component ----------

export default function AiFinanceApp() {
  // Transactions: {id, date, amount, description, category}
  const [transactions, setTransactions] = useState(() => {
    try {
      const raw = localStorage.getItem('af_transactions');
      return raw ? JSON.parse(raw) : [];
    } catch (e) { return []; }
  });

  const [trainedModel, setTrainedModel] = useState(() => {
    const raw = localStorage.getItem('af_trained');
    return raw ? JSON.parse(raw) : null;
  });

  useEffect(() => { localStorage.setItem('af_transactions', JSON.stringify(transactions)); }, [transactions]);
  useEffect(() => { localStorage.setItem('af_trained', JSON.stringify(trainedModel)); }, [trainedModel]);

  // budget settings and goals
  const [budgets, setBudgets] = useState(() => JSON.parse(localStorage.getItem('af_budgets') || '{}'));
  const [goals, setGoals] = useState(() => JSON.parse(localStorage.getItem('af_goals') || '[]'));
  useEffect(() => localStorage.setItem('af_budgets', JSON.stringify(budgets)), [budgets]);
  useEffect(() => localStorage.setItem('af_goals', JSON.stringify(goals)), [goals]);

  // form state
  const [form, setForm] = useState({ date: new Date().toISOString().slice(0, 10), amount: '', description: '' });

  // simple notification messages
  const [message, setMessage] = useState(null);
  useEffect(() => { if (!message) return; const t = setTimeout(() => setMessage(null), 4000); return () => clearTimeout(t); }, [message]);

  // Derived summaries
  const monthlyTotals = useMemo(() => {
    // group by YYYY-MM
    const map = {};
    for (const t of transactions) {
      const key = t.date.slice(0, 7);
      map[key] = (map[key] || 0) + Math.abs(Number(t.amount));
    }
    // sort ascending by month
    const items = Object.keys(map).sort().map((k, i) => ({ month: k, amount: map[k], idx: i }));
    return items;
  }, [transactions]);

  const categoryTotals = useMemo(() => {
    const map = {};
    for (const t of transactions) {
      const c = t.category || 'Uncategorized';
      map[c] = (map[c] || 0) + Math.abs(Number(t.amount));
    }
    return Object.entries(map).map(([cat, amt]) => ({ name: cat, value: amt }));
  }, [transactions]);

  // Budget alerts: if month's spending in a category exceeds budget
  useEffect(() => {
    const nowMonth = new Date().toISOString().slice(0, 7);
    const monthSpendingByCat = {};
    for (const t of transactions) {
      if (t.date.slice(0, 7) !== nowMonth) continue;
      const c = t.category || 'Uncategorized';
      monthSpendingByCat[c] = (monthSpendingByCat[c] || 0) + Math.abs(Number(t.amount));
    }
    for (const cat in budgets) {
      const budget = budgets[cat];
      const spent = monthSpendingByCat[cat] || 0;
      if (budget > 0 && spent / budget >= 0.9) {
        setMessage(`Alert: You're at ${(spent / budget * 100).toFixed(0)}% of your ${cat} budget this month`);
      }
    }
  }, [transactions, budgets]);

  // handle add transaction - auto-categorize
  function addTransaction(e) {
    e && e.preventDefault();
    const amount = parseFloat(form.amount);
    if (Number.isNaN(amount) || !form.date) { setMessage('Enter valid amount and date'); return; }
    let category = keywordCategorize(form.description);
    if (!category && trainedModel) category = predictCategoryClassifier(trainedModel, form.description);
    if (!category) category = 'Uncategorized';
    const newT = { id: Date.now().toString(), date: form.date, amount: amount, description: form.description, category };
    setTransactions((s) => [newT, ...s]);
    setForm({ date: new Date().toISOString().slice(0, 10), amount: '', description: '' });
    setMessage('Transaction added — category: ' + category);
  }

  // sample trainer using user-labeled transactions
  function trainFromLabeled() {
    // build samples from transactions with non-uncategorized tags
    const samples = transactions.filter(t => t.category && t.category !== 'Uncategorized').map(t => ({ desc: t.description, cat: t.category }));
    if (samples.length < 5) { setMessage('Need at least 5 labeled transactions to train'); return; }
    const model = trainSimpleClassifier(samples);
    setTrainedModel(model);
    setMessage('Trained classifier on ' + samples.length + ' examples');
  }

  // CSV import (simple)
  function handleImportCSV(text) {
    // CSV format: date,amount,description,category?
    const lines = text.split(/\r?\n/).map(l => l.trim()).filter(Boolean);
    const parsed = [];
    for (const line of lines) {
      const parts = line.split(',');
      if (parts.length < 2) continue;
      const date = parts[0].trim();
      const amount = parseFloat(parts[1].trim());
      const description = (parts[2] || '').trim();
      const category = parts[3] ? parts[3].trim() : null;
      parsed.push({ id: Date.now().toString() + Math.random().toString(36).slice(2, 8), date, amount, description, category: category || null });
    }
    setTransactions((s) => [...parsed, ...s]);
    setMessage('Imported ' + parsed.length + ' transactions');
  }

  // goal tracking
  function createGoal(name, targetAmount, byDate) {
    const g = { id: Date.now().toString(), name, target: Number(targetAmount), saved: 0, byDate };
    setGoals((s) => [g, ...s]);
    setMessage('Goal created');
  }
  function contributeToGoal(goalId, amount) {
    setGoals((gs) => gs.map(g => g.id === goalId ? { ...g, saved: g.saved + Number(amount) } : g));
    setMessage('Added to goal');
  }

  // Forecasting data preparation
  const lrHistory = useMemo(() => {
    // convert monthlyTotals to numeric x,y pairs with index
    return monthlyTotals.map((m, i) => ({ x: i, y: m.amount }));
  }, [monthlyTotals]);

  const forecast = useMemo(() => linearRegressionForecast(lrHistory, 6), [lrHistory]);

  // small helpers for editing
  function setCategory(txId, cat) {
    setTransactions((s) => s.map(t => t.id === txId ? { ...t, category: cat } : t));
  }
  function deleteTx(txId) {
    setTransactions((s) => s.filter(t => t.id !== txId));
  }

  // quick sample training data injection
  function loadSampleData() {
    const samples = [
      { date: '2025-06-05', amount: -45.34, description: 'Walmart Supermarket', category: 'Groceries' },
      { date: '2025-06-08', amount: -12.5, description: 'Cafe Latte at Central Perk', category: 'Dining' },
      { date: '2025-06-09', amount: -60.0, description: 'Uber trip', category: 'Transport' },
      { date: '2025-07-01', amount: -1200.0, description: 'Monthly Rent', category: 'Rent' },
      { date: '2025-07-03', amount: -90.0, description: 'Electricity Bill Payment', category: 'Utilities' },
      { date: '2025-07-04', amount: -300.0, description: 'Amazon shopping', category: 'Shopping' },
      { date: '2025-08-01', amount: 2000.0, description: 'Salary', category: 'Income' }
    ];
    setTransactions((s) => [...samples, ...s]);
    setMessage('Sample transactions loaded');
  }

  // colors for pie
  const COLORS = ['#8884d8', '#82ca9d', '#ffc658', '#ff8042', '#8dd1e1', '#a4de6c', '#d0ed57', '#a28dd1'];

  // ---------- Render UI ----------
  return (
    <div className="p-6 max-w-6xl mx-auto">
      <header className="mb-6">
        <h1 className="text-3xl font-bold">AI Finance — Personal Finance Assistant</h1>
        <p className="text-sm text-gray-600">Automated categorization • Predictive spending • Goal tracking • Budget alerts</p>
      </header>

      {message && <div className="mb-4 p-2 bg-yellow-100 rounded">{message}</div>}

      <section className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-6">
        <div className="col-span-2 p-4 bg-white rounded shadow">
          <h2 className="font-semibold">Add Transaction</h2>
          <form className="mt-3" onSubmit={addTransaction}>
            <div className="flex gap-2">
              <input type="date" value={form.date} onChange={e => setForm(f => ({ ...f, date: e.target.value }))} className="p-2 border rounded flex-1" />
              <input placeholder="Amount (use - for expense)" type="number" step="0.01" value={form.amount} onChange={e => setForm(f => ({ ...f, amount: e.target.value }))} className="p-2 border rounded w-36" />
            </div>
            <input placeholder="Description" value={form.description} onChange={e => setForm(f => ({ ...f, description: e.target.value }))} className="mt-2 p-2 border rounded w-full" />
            <div className="flex gap-2 mt-2">
              <button className="px-3 py-2 rounded bg-blue-600 text-white" type="submit">Add</button>
              <button type="button" className="px-3 py-2 rounded border" onClick={() => { setForm({ date: new Date().toISOString().slice(0,10), amount: '', description: ''}); }}>Clear</button>
              <button type="button" className="px-3 py-2 rounded border" onClick={loadSampleData}>Load Sample</button>
            </div>
          </form>

          <div className="mt-4">
            <h3 className="font-medium">Import CSV</h3>
            <textarea placeholder="date,amount,description,category (category optional)\n2025-08-01, -45.00, Walmart" rows={3} className="w-full p-2 border rounded mt-2" id="csvarea"></textarea>
            <div className="mt-2 flex gap-2">
              <button className="px-3 py-2 border rounded" onClick={() => handleImportCSV(document.getElementById('csvarea').value)}>Import</button>
              <button className="px-3 py-2 border rounded" onClick={trainFromLabeled}>Train Classifier</button>
            </div>
            <p className="text-xs text-gray-500 mt-2">Tip: Correct categories after import to build training data.</p>
          </div>
        </div>

        <aside className="p-4 bg-white rounded shadow">
          <h2 className="font-semibold">Budgets & Goals</h2>
          <div className="mt-3">
            <h4 className="font-medium">Set Budget</h4>
            <BudgetForm budgets={budgets} setBudgets={setBudgets} />
          </div>
          <div className="mt-3">
            <h4 className="font-medium">Goals</h4>
            <GoalForm onCreate={createGoal} onContribute={contributeToGoal} goals={goals} />
          </div>
        </aside>
      </section>

      <section className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-6">
        <div className="p-4 bg-white rounded shadow col-span-2">
          <h2 className="font-semibold">Predictive Spending Dashboard</h2>
          <div className="mt-3" style={{ height: 280 }}>
            <ResponsiveContainer>
              <LineChart data={[...monthlyTotals.map((m,i)=>({ name: m.month, amount: m.amount })), ...forecast.map((f, i)=>({ name: 'F+'+(i+1), amount: f.y }))]}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="name" />
                <YAxis />
                <Tooltip formatter={(v)=>fmt(v)} />
                <Line type="monotone" dataKey="amount" stroke="#8884d8" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-4 grid grid-cols-1 md:grid-cols-3 gap-3">
            <div className="p-3 border rounded">
              <h4 className="font-medium">This Month</h4>
              <div className="text-xl font-bold">{fmt(monthlyTotals.length ? monthlyTotals[monthlyTotals.length-1].amount : 0)}</div>
            </div>
            <div className="p-3 border rounded">
              <h4 className="font-medium">Forecast (next 3 months avg)</h4>
              <div className="text-xl font-bold">{fmt(forecast.slice(0,3).reduce((a,b)=>a+b.y,0)/Math.max(1,Math.min(3,forecast.length)))}</div>
            </div>
            <div className="p-3 border rounded">
              <h4 className="font-medium">Top Category</h4>
              <div className="text-xl font-bold">{categoryTotals.length ? categoryTotals.reduce((a,b)=>a.value>b.value?a:b).name : '—'}</div>
            </div>
          </div>
        </div>

        <div className="p-4 bg-white rounded shadow">
          <h3 className="font-semibold">Spending by Category</h3>
          <div style={{ height: 240 }} className="mt-2">
            <ResponsiveContainer>
              <PieChart>
                <Pie data={categoryTotals} dataKey="value" nameKey="name" outerRadius={80} label>
                  {categoryTotals.map((entry, idx) => <Cell key={`c-${idx}`} fill={COLORS[idx % COLORS.length]} />)}
                </Pie>
              </Pie>
            </PieChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="bg-white rounded shadow p-4">
        <h2 className="font-semibold">Transactions</h2>
        <div className="mt-3 overflow-auto" style={{ maxHeight: 320 }}>
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-gray-500 uppercase">
              <tr><th>Date</th><th>Description</th><th>Category</th><th className="text-right">Amount</th><th></th></tr>
            </thead>
            <tbody>
              {transactions.map(tx => (
                <tr key={tx.id} className="border-t">
                  <td className="py-2">{tx.date}</td>
                  <td className="py-2">{tx.description}</td>
                  <td className="py-2">
                    <select value={tx.category || 'Uncategorized'} onChange={(e)=>setCategory(tx.id, e.target.value)} className="p-1 border rounded">
                      {SAMPLE_CATEGORIES.map(s=> <option key={s.cat} value={s.cat}>{s.cat}</option>)}
                      <option value="Income">Income</option>
                      <option value="Uncategorized">Uncategorized</option>
                    </select>
                  </td>
                  <td className="py-2 text-right">{fmt(tx.amount)}</td>
                  <td className="py-2 text-right"><button className="px-2 py-1 text-xs border rounded" onClick={()=>deleteTx(tx.id)}>Delete</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <footer className="text-xs text-gray-500 mt-4">Built with a lightweight in-browser AI classifier and linear forecasting — connect to a secure backend for production (server-side ML, encrypted storage, bank integrations).</footer>
    </div>
  );
}

// ---------- Subcomponents ----------
function BudgetForm({ budgets, setBudgets }) {
  const [cat, setCat] = useState('Groceries');
  const [amount, setAmount] = useState('');
  function save() {
    if (!amount) return; setBudgets({ ...budgets, [cat]: Number(amount) }); setAmount('');
  }
  return (
    <div>
      <div className="flex gap-2">
        <select value={cat} onChange={e=>setCat(e.target.value)} className="p-2 border rounded flex-1">
          {SAMPLE_CATEGORIES.map(s => <option key={s.cat} value={s.cat}>{s.cat}</option>)}
        </select>
        <input placeholder="Monthly Budget" value={amount} onChange={e=>setAmount(e.target.value)} className="p-2 border rounded w-36" />
      </div>
      <div className="mt-2 flex gap-2">
        <button onClick={save} className="px-3 py-2 border rounded">Save</button>
        <button onClick={()=>setBudgets({})} className="px-3 py-2 border rounded">Clear All</button>
      </div>
      <div className="mt-2 text-xs">
        {Object.keys(budgets).length === 0 ? <div className="text-gray-500">No budgets set</div> : Object.entries(budgets).map(([k,v]) => <div key={k}>{k}: {fmt(v)}</div>)}
      </div>
    </div>
  );
}

function GoalForm({ onCreate, onContribute, goals }) {
  const [name, setName] = useState('');
  const [target, setTarget] = useState('');
  const [byDate, setByDate] = useState('');
  const [contribValue, setContribValue] = useState('');
  return (
    <div>
      <div className="flex gap-2">
        <input placeholder="Goal name" value={name} onChange={e=>setName(e.target.value)} className="p-2 border rounded flex-1" />
        <input placeholder="Target" value={target} onChange={e=>setTarget(e.target.value)} className="p-2 border rounded w-28" />
      </div>
      <div className="flex gap-2 mt-2">
        <input type="date" value={byDate} onChange={e=>setByDate(e.target.value)} className="p-2 border rounded" />
        <button onClick={()=>{ onCreate(name, target, byDate); setName(''); setTarget(''); setByDate(''); }} className="px-3 py-2 border rounded">Create</button>
      </div>

      <div className="mt-3 text-xs">
        {goals.length === 0 ? <div className="text-gray-500">No goals</div> : goals.map(g => (
          <div key={g.id} className="border p-2 rounded mb-2">
            <div className="flex justify-between"><div className="font-medium">{g.name}</div><div>{fmt(g.saved)} / {fmt(g.target)}</div></div>
            <div className="text-xs text-gray-500">By: {g.byDate || '—'}</div>
            <div className="mt-2 flex gap-2">
              <input placeholder="amount" value={contribValue} onChange={e=>setContribValue(e.target.value)} className="p-1 border rounded w-32" />
              <button onClick={()=>{ onContribute(g.id, contribValue); setContribValue(''); }} className="px-2 py-1 border rounded">Add</button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
