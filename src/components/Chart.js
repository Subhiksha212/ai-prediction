import React from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from 'recharts';

const Chart = ({ results = [] }) => {
  // Ensure we have data to display
  if (!results || results.length === 0) {
    return (
      <div className="w-full h-[420px] flex items-center justify-center bg-gray-50 rounded-lg border border-gray-200">
        <p className="text-gray-500">No prediction results available</p>
      </div>
    );
  }

  // Calculate dynamic height based on number of drugs
  const barHeight = 45; // Height per bar
  const minHeight = 300;
  const calculatedHeight = Math.max(results.length * barHeight + 100, minHeight);

  return (
    <div 
      className="w-full bg-white rounded-lg shadow-md p-6"
      style={{ height: `${calculatedHeight}px`, minHeight: '400px' }}
    >
      <h2 className="text-xl font-bold text-gray-800 mb-4">Prediction Confidence Scores</h2>
      
      <div style={{ width: '100%', height: `${calculatedHeight - 80}px` }}>
        <ResponsiveContainer width="100%" height="100%" minWidth={300}>
          <BarChart
            data={results}
            layout="vertical"
            margin={{ left: 180, right: 40, top: 10, bottom: 10 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />

            <XAxis
              type="number"
              domain={[0, 1]}
              tick={{ fontSize: 12, fill: '#64748b' }}
              axisLine={false}
              tickLine={false}
              label={{ value: 'Interaction Score', position: 'insideBottomRight', offset: -5 }}
            />

            <YAxis
              dataKey="drug"
              type="category"
              width={170}
              tick={{ fontSize: 12, fill: '#334155', fontWeight: 500 }}
              axisLine={false}
              tickLine={false}
            />

            <Tooltip
              formatter={(value) => {
                if (typeof value === 'number') {
                  return [(value * 100).toFixed(2) + '%', 'Score'];
                }
                return value;
              }}
              contentStyle={{
                backgroundColor: '#1e293b',
                border: '1px solid #475569',
                borderRadius: '6px',
                padding: '8px 12px',
                color: '#fff',
              }}
            />

            <Bar
              dataKey="score"
              radius={[0, 8, 8, 0]}
              barSize={35}
              animationDuration={800}
            >
              {results.map((entry, index) => (
                <Cell
                  key={`cell-${index}`}
                  fill={
                    entry.score >= 0.75
                      ? '#10b981' // Green for high score
                      : entry.score >= 0.5
                      ? '#3b82f6' // Blue for medium score
                      : entry.score >= 0.25
                      ? '#f59e0b' // Amber for low score
                      : '#ef4444' // Red for very low score
                  }
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Summary Stats */}
      <div className="mt-6 grid grid-cols-3 gap-4">
        <div className="bg-green-50 p-3 rounded-lg border border-green-200">
          <p className="text-sm text-green-700 font-semibold">Top Hit</p>
          <p className="text-lg font-bold text-green-900">{results[0]?.drug || 'N/A'}</p>
          <p className="text-sm text-green-600">{(results[0]?.score * 100).toFixed(1)}% Match</p>
        </div>
        
        <div className="bg-blue-50 p-3 rounded-lg border border-blue-200">
          <p className="text-sm text-blue-700 font-semibold">Total Screened</p>
          <p className="text-lg font-bold text-blue-900">{results.length}</p>
          <p className="text-sm text-blue-600">Drugs analyzed</p>
        </div>
        
        <div className="bg-purple-50 p-3 rounded-lg border border-purple-200">
          <p className="text-sm text-purple-700 font-semibold">Avg Score</p>
          <p className="text-lg font-bold text-purple-900">
            {(results.reduce((sum, d) => sum + (d.score || 0), 0) / results.length * 100).toFixed(1)}%
          </p>
          <p className="text-sm text-purple-600">Average match</p>
        </div>
      </div>
    </div>
  );
};

export default Chart;