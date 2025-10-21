import fetch from 'node-fetch';

export async function createChat(payload: Record<string, unknown>, maxAttempts = 5) {
  let backoff = 500;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const resp = await fetch('https://api.groq.com/openai/v1/chat/completions', {
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${process.env.GROQ_API_KEY}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify(payload)
    });

    if (resp.status < 500 && resp.status !== 429) {
      if (!resp.ok) {
        throw new Error(`Groq error ${resp.status}`);
      }
      return resp;
    }

    const retryAfter = Number(resp.headers.get('retry-after') ?? backoff / 1000);
    const wait = resp.status === 429 ? retryAfter * 1000 : backoff;
    const jitter = Math.random() * 0.25 * wait;
    await new Promise((resolve) => setTimeout(resolve, wait + jitter));
    backoff = Math.min(backoff * 2, 8000);
    console.warn(`Retrying attempt ${attempt} after ${resp.status}`);
  }

  throw new Error('Exceeded retry budget');
}

createChat({ model: 'mixtral-8x7b-32768', messages: [{ role: 'user', content: 'ping' }] }).catch(console.error);
