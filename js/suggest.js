// Sign Bridge Web - word suggestions.
//
// A port of the prefix index in main.py. model/words.json holds the
// 20,000 most common English words (from the wordfreq library), most
// common first. For every prefix of 2 to 10 letters we keep the first 10
// words that start with it, so a lookup is instant.

const COMMON_CONTEXT = {
  i: ["am", "will", "can"],
  you: ["are", "can", "will"],
  we: ["are", "can", "will"],
  they: ["are", "will", "can"],
  he: ["is", "will", "can"],
  she: ["is", "will", "can"],
  it: ["is", "will", "can"],
  how: ["are", "do", "can"],
  what: ["is", "are", "do"],
  where: ["is", "are", "can"],
  good: ["morning", "evening", "night"],
  thank: ["you"],
  see: ["you"],
  hello: ["world", "there", "everyone"],
};

export class Suggester {
  constructor(words) {
    this.index = new Map();
    for (const word of words) {
      const maxPrefix = Math.min(word.length, 10);
      for (let len = 2; len <= maxPrefix; len++) {
        const prefix = word.slice(0, len);
        let list = this.index.get(prefix);
        if (!list) this.index.set(prefix, (list = []));
        if (list.length < 10) list.push(word);
      }
    }
  }

  static async load(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Could not load words (${response.status})`);
    return new Suggester(await response.json());
  }

  // The letters after the last space or punctuation mark.
  static currentWord(text) {
    const match = text.match(/[A-Za-z]+$/);
    return match ? match[0].toLowerCase() : "";
  }

  // The last finished word. Small improvement over main.py: after
  // "THANK " (sentence ends in a space) the finished word is "thank",
  // so the context suggestions ("you") show up right away.
  static previousWord(text) {
    const parts = text.trim().split(/\s+/).filter(Boolean);
    if (/\s$/.test(text)) return parts.length ? parts[parts.length - 1].toLowerCase() : "";
    return parts.length < 2 ? "" : parts[parts.length - 2].toLowerCase();
  }

  // Up to 3 suggestions for the sentence typed so far.
  suggest(text) {
    const word = Suggester.currentWord(text);
    if (word.length >= 2) return (this.index.get(word) || []).slice(0, 3);
    return (COMMON_CONTEXT[Suggester.previousWord(text)] || []).slice(0, 3);
  }
}
