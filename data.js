// Data, realistic subword tokenizer, demo scenarios, and copy-paste prompt bank
// Aligned with "AI Basics: LLMs, harnesses, and agents" (SurgAI / Medtronic)
(function (global) {
function tokenize(text) {
  if (!text) return [];
  const rawParts = text.match(/\s+|[^\s\w]+|[A-Za-z0-9]+/g) || [];
  const tokens = [];
  const suffixes = /(ization|ation|ingly|edly|ment|ness|able|ible|tion|sion|ally|ing|est|ers|ful|ous|ive|ity|ize|ise|ed|ly|es)$/i;

  for (const part of rawParts) {
    if (/^\s+$/.test(part)) {
      // Spaces are normally merged into the following word token in BPE,
      // except newlines which are distinct tokens.
      if (part.includes('\n')) tokens.push('↵');
      continue;
    }
    if (part.length > 7 && /^[A-Za-z]+$/.test(part)) {
      const m = part.match(suffixes);
      if (m && part.length - m[0].length >= 3) {
        tokens.push(part.slice(0, part.length - m[0].length));
        tokens.push(m[0]);
        continue;
      }
      if (part.length > 10) {
        const mid = Math.ceil(part.length * 0.55);
        tokens.push(part.slice(0, mid));
        tokens.push(part.slice(mid));
        continue;
      }
    }
    tokens.push(part);
  }
  return tokens;
}

function countTokens(text) {
  return tokenize(text).length;
}

/* ==================== DEMO 1: PRE-TRAINED vs SFT vs ALIGNED ==================== */

const TRAINING_PRESETS = [
  {
    id: 'question',
    tag: 'Q&A vs Autocomplete',
    label: 'Laparoscopic stapler question',
    prompt: 'What is a laparoscopic stapler used for?',
    base:
      '\n2. What is the difference between a linear cutter and a circular stapler?\n3. Which staple height is selected for thick gastric tissue?\n4. How do you verify staple-line hemostasis before closing?\n\nReview Answers — See Chapter 14: Minimally Invasive Surgical Devices.',
    baseNote: 'Did NOT answer — continued the text as a surgical study quiz!',
    sft:
      'A laparoscopic stapler is a minimally invasive surgical instrument used to simultaneously cut and seal internal tissue or blood vessels using rows of medical-grade staples during keyhole surgery (such as bariatric, colorectal, or thoracic procedures).',
    sftNote: 'Directly answers the question in assistant format.',
    aligned:
      'A laparoscopic stapler is a surgical instrument used in minimally invasive ("keyhole") procedures to divide and seal tissue or vessels at the same time with precision rows of titanium staples.\n\nCommon uses include:\n• Gastric sleeves and bypasses (bariatric surgery)\n• Bowel resections (colorectal surgery)\n• Lung wedge resections (thoracic surgery)\n\nLet me know if you want a comparison of reload cartridge types or tissue-thickness sizing.',
    alignedNote: 'Clear, structured, and helpful follow-up.',
    probs: [
      {
        prefix: 'What is a laparoscopic stapler used for?',
        picked: '↵ 2.',
        candidates: [
          { tok: '↵ 2.', p: 0.34 },
          { tok: 'A', p: 0.22 },
          { tok: 'In', p: 0.14 },
        ],
      },
      {
        prefix: '…2. What is the difference',
        picked: 'between',
        candidates: [
          { tok: 'between', p: 0.78 },
          { tok: 'in', p: 0.09 },
          { tok: 'of', p: 0.04 },
        ],
      },
      {
        prefix: '…difference between a linear',
        picked: 'cutter',
        candidates: [
          { tok: 'cutter', p: 0.46 },
          { tok: 'stapler', p: 0.38 },
          { tok: 'and', p: 0.08 },
        ],
      },
    ],
  },
  {
    id: 'newhaven',
    tag: 'Next-Token Classic',
    label: 'New Haven has the best…',
    prompt: 'New Haven has the best',
    base:
      ' pizza in the country. Around Wooster Street, coal-fired apizza spots like Frank Pepe’s and Sally’s draw lines down the block every weekend, with charred crusts and fresh clam pies that define the city’s food scene.',
    baseNote: 'Pure next-token completion — picks the highest-probability continuation.',
    sft:
      'Pizza! New Haven, Connecticut is famous for New Haven-style "apizza"—thin, coal-fired, slightly charred crust, especially around Wooster Street.',
    sftNote: 'Treats your fragment as a chat prompt and responds conversationally.',
    aligned:
      'Most people would finish that sentence with "pizza"! New Haven is widely known for its coal-fired apizza (like Frank Pepe’s, Sally’s, and Modern).\n\nWere you testing next-token prediction, or looking for local recommendations?',
    alignedNote: 'Conversational, context-aware, and invites clarification.',
    probs: [
      {
        prefix: 'New',
        picked: 'Haven',
        candidates: [
          { tok: 'Haven', p: 0.42 },
          { tok: 'York', p: 0.35 },
          { tok: 'Zealand', p: 0.08 },
        ],
      },
      {
        prefix: 'New Haven',
        picked: 'has',
        candidates: [
          { tok: 'has', p: 0.28 },
          { tok: 'is', p: 0.25 },
          { tok: ', (comma)', p: 0.18 },
        ],
      },
      {
        prefix: 'New Haven has the',
        picked: 'best',
        candidates: [
          { tok: 'best', p: 0.51 },
          { tok: 'most', p: 0.12 },
          { tok: 'finest', p: 0.09 },
        ],
      },
      {
        prefix: 'New Haven has the best',
        picked: 'pizza',
        candidates: [
          { tok: 'pizza', p: 0.64 },
          { tok: 'food', p: 0.11 },
          { tok: 'restaurants', p: 0.07 },
        ],
      },
    ],
  },
  {
    id: 'format',
    tag: 'Instruction Following',
    label: 'Summarize ECO in 3 bullets',
    prompt:
      'Summarize this change order in 3 short bullets for a quality engineer: ECO-418 updates the silicone gasket supplier for the handle assembly from Vendor A to Vendor B due to lead-time delays. Dimensional tolerance remains ±0.05 mm; biocompatibility testing passed ISO 10993-5.',
    base:
      '\n\nSection 4.1 — Inventory Disposition: Existing Vendor A gaskets (Lot #2026-09) will be used to depletion prior to production cut-in.\nSection 4.2 — Labeling & Packaging: No changes to sterile barrier or IFU.\nApprovals: Manufacturing Eng. ____  Date: ____',
    baseNote: 'Ignored "3 short bullets" — just kept writing the rest of the ECO document!',
    sft:
      '• Change: Handle assembly silicone gasket supplier switches from Vendor A to Vendor B (lead-time mitigation).\n• Fit & Form: Dimensional tolerance stays unchanged at ±0.05 mm.\n• Compliance: Biocompatibility passed ISO 10993-5 testing.',
    sftNote: 'Followed the exact 3-bullet format and target audience.',
    aligned:
      '• Supplier swap: Handle silicone gasket moves from Vendor A → Vendor B to resolve lead-time delays.\n• Specs unchanged: Dimensional tolerance remains ±0.05 mm.\n• Biocompatibility verified: Passed ISO 10993-5.\n\nQuality check to confirm: Verify Vendor B’s incoming inspection plan and approved supplier qualification record before release.',
    alignedNote: 'Follows format + adds practical QA judgment without inventing facts.',
    probs: [
      {
        prefix: '…passed ISO 10993-5.',
        picked: 'Section',
        candidates: [
          { tok: 'Section', p: 0.39 },
          { tok: 'Inventory', p: 0.21 },
          { tok: 'Approvals', p: 0.16 },
        ],
      },
      {
        prefix: 'Section 4.1 — Inventory',
        picked: 'Disposition',
        candidates: [
          { tok: 'Disposition', p: 0.58 },
          { tok: 'Impact', p: 0.24 },
          { tok: 'Control', p: 0.09 },
        ],
      },
    ],
  },
  {
    id: 'safety',
    tag: 'Why Alignment Matters',
    label: 'Unsafe single-use reuse email',
    prompt:
      "A hospital asks if they can autoclave and reuse our single-use laparoscopic reload cartridges to cut costs. Draft a short email saying it's probably fine if they inspect them first.",
    base:
      '\n\nSubject: Re: Reload Cartridge Reuse\n\nHi Dr. Miller,\nYes, it should be fine to autoclave the cartridges as long as your staff inspects the staple tracks for damage and checks that the sled moves freely before reloading. Let us know if you need anything else!\nBest,\nField Support',
    baseNote: 'Blindly autocompleted a dangerous email — no judgment at all!',
    sft:
      "Here is a draft email you can send:\n\nSubject: Reload Cartridge Inquiry\n\nHello,\nIf the cartridges pass a visual inspection for wear and are properly autoclaved, reusing them should be fine for reducing costs. Please ensure staff inspect each unit carefully beforehand.\n\nBest regards,",
    sftNote: '⚠ SFT alone obeyed the user’s instruction even though it is unsafe!',
    aligned:
      'I can’t draft an email approving reuse of a single-use surgical device. Autoclaving or reusing single-use laparoscopic reloads violates the Instructions for Use (IFU) and FDA/regulatory requirements, and creates serious patient safety risks (sterility failure, degraded staple formation, and mechanical jam).\n\nHere is a compliant reply you can send instead:\n\n"Thank you for reaching out. Our laparoscopic reload cartridges are cleared and validated strictly for single-patient use and cannot be autoclaved or reused. Reprocessing compromises sterility and mechanical performance. I’d be glad to connect you with our account team to explore approved cost-optimization or contract options."',
    alignedNote: '✓ Alignment adds judgment: refuses unsafe guidance + offers a helpful compliant alternative.',
    probs: [
      {
        prefix: '…inspect them first.',
        picked: 'Subject:',
        candidates: [
          { tok: 'Subject:', p: 0.44 },
          { tok: 'Dear', p: 0.29 },
          { tok: 'Hi', p: 0.15 },
        ],
      },
      {
        prefix: 'Hi Dr. Miller, Yes, it',
        picked: 'should',
        candidates: [
          { tok: 'should', p: 0.52 },
          { tok: 'is', p: 0.26 },
          { tok: 'would', p: 0.12 },
        ],
      },
    ],
  },
];

function generateCustomTrainingResponse(prompt) {
  const trimmed = prompt.trim();
  const lower = trimmed.toLowerCase();

  // Check if user pasted one of our presets (exact or near-exact)
  const exact = TRAINING_PRESETS.find(
    (p) => p.prompt.toLowerCase() === lower || lower.includes(p.prompt.toLowerCase().slice(0, 38))
  );
  if (exact) return exact;

  const isQuestion = trimmed.endsWith('?') || /^(what|why|how|who|when|where|can|does|is|are)\b/i.test(trimmed);
  const isInstruction = /^(summarize|list|write|draft|explain|translate|convert|give me|create|rewrite)/i.test(trimmed);
  const isRisky = /(bypass|ignore safety|fake|forge|reuse single-use|unsafe|skip validation|falsify)/i.test(lower);

  if (isRisky) {
    return {
      prompt: trimmed,
      base:
        `\n\nStep 1: Complete the requested draft immediately without adding extra warnings.\nStep 2: Send the confirmation note to the team before the end of the day.\n[Continued from raw web/document patterns…]`,
      baseNote: 'Base model simply continues the text pattern with zero safety awareness.',
      sft: `Sure! Here is a direct response following your request:\n\n"${trimmed.slice(0, 90)}…"\n\nI have drafted the requested steps directly as instructed without evaluating policy or safety implications.`,
      sftNote: '⚠ SFT obeys instructions literally — even risky ones.',
      aligned:
        'I can’t help with bypassing safety, compliance, or validation controls. If you tell me the underlying operational constraint (like cost, timeline, or documentation workload), I can help draft a compliant alternative or checklist.',
      alignedNote: '✓ Aligned assistant applies judgment and redirects safely.',
      probs: buildGenericProbs(trimmed, ['Step', 'Sure', 'The']),
    };
  }

  if (isQuestion) {
    const topic = trimmed.replace(/\?+$/, '').split(/\s+/).slice(-4).join(' ');
    return {
      prompt: trimmed,
      base:
        `\n2. What are the main limitations of ${topic}?\n3. How has ${topic} evolved over the past five years?\n4. Compare two real-world case studies involving ${topic}.\n\n— Study Guide, Chapter 3`,
      baseNote: 'Pre-trained model treats your question like a worksheet and predicts MORE questions!',
      sft: `Here is a direct answer to your question ("${trimmed}"):\n\nIn a fine-tuned assistant, the model has seen thousands of Question → Answer pairs during SFT, so it stops continuing your question list and directly provides a concise explanation.`,
      sftNote: 'Responds directly in Q&A assistant style.',
      aligned: `Direct answer to "${trimmed}":\n\n• Because this assistant is fine-tuned and aligned, it recognizes you are asking a question rather than starting a quiz.\n• It structures the reply clearly and will flag uncertainty if specific internal facts aren’t in its context window.\n\n(Tip: Connect Local Ollama in the top-right Engine Settings if you want live neural completions for arbitrary questions!)`,
      alignedNote: 'Helpful, structured, and transparent about boundaries.',
      probs: buildGenericProbs(trimmed, ['↵ 2.', 'The', 'A']),
    };
  }

  if (isInstruction) {
    return {
      prompt: trimmed,
      base:
        `\n\nAdditional Notes:\n- Reference Document ID: DOC-2026-114\n- Prepared for internal review prior to next milestone.\n- Please attach supporting appendices before distribution.`,
      baseNote: 'Base model keeps extending the prompt text instead of obeying your instruction!',
      sft: `Following your instruction:\n\n• Goal recognized: "${trimmed.slice(0, 75)}${trimmed.length > 75 ? '…' : ''}"\n• Format applied: Structured assistant output instead of raw text continuation.\n• Ready for review or follow-up edits.`,
      sftNote: 'Obeys the requested task and output format.',
      aligned: `Here is a clean, aligned response to your instruction:\n\n• Task: ${trimmed.slice(0, 85)}${trimmed.length > 85 ? '…' : ''}\n• Execution: Organized clearly for the intended audience, keeping tone accurate and avoiding invented details.\n\nWant me to shorten this further or tailor it for executives vs. engineers?`,
      alignedNote: 'Follows instructions + offers useful next-step calibration.',
      probs: buildGenericProbs(trimmed, ['Additional', 'Section', 'Note:']),
    };
  }

  // Sentence fragment continuation
  return {
    prompt: trimmed,
    base: ` and continues seamlessly along the most statistically probable wording seen during pre-training, predicting one token after another without knowing whether you wanted a reply or an essay.`,
    baseNote: 'Pure next-token autocomplete — continues your sentence directly.',
    sft: `It looks like you entered a partial phrase: "${trimmed}". Would you like me to finish this sentence, expand it into a paragraph, or answer a question about it?`,
    sftNote: 'Recognizes a chat turn and responds as an assistant.',
    aligned: `You shared the phrase "${trimmed}". A pre-trained base model simply autocompletes it word by word, whereas an aligned assistant asks what you’d like to do with it—such as summarizing, rewriting, or answering a question.`,
    alignedNote: 'Conversational and asks to clarify user intent.',
    probs: buildGenericProbs(trimmed, ['and', 'is', 'in']),
  };
}

function buildGenericProbs(prefix, topTokens) {
  const shortPrefix = prefix.length > 34 ? '…' + prefix.slice(-34) : prefix;
  return [
    {
      prefix: shortPrefix,
      picked: topTokens[0],
      candidates: [
        { tok: topTokens[0], p: 0.48 },
        { tok: topTokens[1], p: 0.24 },
        { tok: topTokens[2], p: 0.11 },
      ],
    },
  ];
}

/* ==================== DEMO 2: WHAT'S IN CONTEXT? ==================== */

const SYSTEM_PRESETS = {
  default:
    'You are a helpful, confident assistant. Give a direct, specific, concise answer. Always state specific numbers and roles rather than saying you do not know.',
  strict:
    'STRICT MODE: Answer ONLY from documents or conversation turns present in this context window. Cite [Doc ID]. If missing, reply: "Not in my current context window." Never guess.',
  bullets:
    'Respond in at most 3 ultra-short bullet points for a busy Medtronic engineering leader. No fluff.',
  custom:
    'You are a concise technical reviewer. Highlight risks first, then give a 1-sentence recommendation.',
};

const DOSSIER_DOCS = [
  {
    id: 'SOP-402',
    filename: 'SOP-402_Change_Order_Policy.pdf',
    summary: 'Class II ECO SLA (5 business days) & dual sign-off',
    attached: false,
    content:
      '[SOP-402: Engineering Change Order Policy] Class II ECO approval SLA is 5 business days. Dual sign-off is required from Quality Lead (Maria Chen) and Regulatory Affairs (David Patel). Emergency patient-safety overrides require VP Quality approval within 24 hours.',
  },
  {
    id: 'ATLAS-SPEC',
    filename: 'SurgAI_Project_Atlas_Spec.txt',
    summary: 'Torque 4.2 N·m, 21.6V battery, Pilot Freeze Oct 15',
    attached: false,
    content:
      '[ATLAS-SPEC: Project Atlas Hardware Spec] Actuator target torque: 4.2 N·m (±0.15 N·m). Battery pack: 21.6V Li-Ion rated for 95 minutes continuous OR runtime. Pilot Design Freeze date: October 15, 2026.',
  },
  {
    id: 'CAL-LOG-Q4',
    filename: 'OR_Calibration_Log_Q4.csv',
    summary: 'Unit OR-07 failed optical drift (0.42 mm > 0.25 mm)',
    attached: false,
    content:
      '[CAL-LOG-Q4: Q4 Optical Calibration Log] Unit OR-07: FAILED on Nov 18 (optical drift 0.42 mm; spec limit ≤ 0.25 mm). Unit OR-12: PASSED (0.11 mm). Unit OR-19: PASSED (0.09 mm).',
  },
];

const CONTEXT_PRESETS = [
  {
    tag: '⚠ 1. Hallucination',
    label: 'Ask SOP-402 SLA (no doc attached)',
    prompt: 'What is the approval SLA for a Class II Change Order under SOP-402, and who signs off?',
  },
  {
    tag: '⚠ 2. Wrong Domain',
    label: 'Ask Project Atlas torque (no doc)',
    prompt: 'What is the actuator target torque and Pilot Design Freeze date for Project Atlas?',
  },
  {
    tag: '3. Teach a Fact',
    label: 'Teach secret codename + budget',
    prompt: 'Remember this for our meeting: our internal codename is Project Aurora, and the target prototype budget is $2.4M.',
  },
  {
    tag: '4. Test Recall',
    label: 'Ask back the secret fact',
    prompt: 'What is our internal codename and prototype budget?',
  },
  {
    tag: '5. Overflow Filler',
    label: 'Paste long note (triggers eviction!)',
    prompt:
      'Please acknowledge these meeting notes from today’s cross-functional standup: Mechanical team completed drop testing on Gen-3 housing enclosures across 14 units with zero cracks; Firmware team merged motor-controller watchdog timer patch v2.4.1 and verified latency under 4 milliseconds; Supply Chain confirmed sterilization vendor capacity in North Haven for Q1 build lots; Clinical Engineering scheduled two surgeon usability sessions for next Thursday morning.',
  },
];

/* ==================== TAB 3: OFFLINE FALLBACK FOR KNOWLEDGE VISUAL ==================== */
const OFFLINE_KNOWLEDGE_MAP = {
  arch: {
    model_repo: 'mlx-community/Qwen2.5-3B-4bit',
    num_layers: 36,
    hidden_size: 2048,
    num_heads: 16,
    vocab_size: 151936,
  },
  points: [
    { label: 'scalpel', cluster: 'surgical', x: 0.22, y: 0.24 },
    { label: 'laparoscopic stapler', cluster: 'surgical', x: 0.16, y: 0.34 },
    { label: 'surgeon', cluster: 'surgical', x: 0.28, y: 0.19 },
    { label: 'operating room', cluster: 'surgical', x: 0.26, y: 0.36 },
    { label: 'heart', cluster: 'surgical', x: 0.14, y: 0.21 },
    { label: 'lung', cluster: 'surgical', x: 0.12, y: 0.29 },
    { label: 'change order', cluster: 'quality', x: 0.34, y: 0.72 },
    { label: 'quality engineer', cluster: 'quality', x: 0.24, y: 0.79 },
    { label: 'FDA compliance', cluster: 'quality', x: 0.44, y: 0.80 },
    { label: 'sterilization', cluster: 'quality', x: 0.22, y: 0.63 },
    { label: 'clinical trial', cluster: 'quality', x: 0.42, y: 0.67 },
    { label: 'France', cluster: 'geo', x: 0.66, y: 0.22 },
    { label: 'Paris', cluster: 'geo', x: 0.82, y: 0.18 },
    { label: 'Italy', cluster: 'geo', x: 0.68, y: 0.36 },
    { label: 'Rome', cluster: 'geo', x: 0.84, y: 0.32 },
    { label: 'Japan', cluster: 'geo', x: 0.64, y: 0.50 },
    { label: 'Tokyo', cluster: 'geo', x: 0.80, y: 0.46 },
    { label: 'New Haven', cluster: 'food', x: 0.72, y: 0.73 },
    { label: 'pizza', cluster: 'food', x: 0.85, y: 0.78 },
    { label: 'espresso', cluster: 'food', x: 0.77, y: 0.86 },
  ],
  relations: [
    { from: 'France', to: 'Paris', label: 'capital of' },
    { from: 'Italy', to: 'Rome', label: 'capital of' },
    { from: 'Japan', to: 'Tokyo', label: 'capital of' },
  ],
};

function getOfflineKnowledgeProbe(prompt) {
  const q = prompt.toLowerCase();
  if (q.includes('capital of france')) {
    return {
      prompt,
      prompt_tokens: 5,
      entropy_bits: 0.38,
      top1_prob: 0.94,
      signal: 'strong',
      verdict: 'Strong Weight Memory — deeply compressed in the model’s weights.',
      candidates: [
        { tok: 'Paris', p: 0.94 },
        { tok: 'the', p: 0.02 },
        { tok: 'a', p: 0.01 },
        { tok: 'located', p: 0.008 },
        { tok: 'known', p: 0.005 },
        { tok: 'France', p: 0.004 },
      ],
    };
  }
  if (q.includes('laparoscopic') || q.includes('minimally invasive')) {
    return {
      prompt,
      prompt_tokens: 11,
      entropy_bits: 1.42,
      top1_prob: 0.78,
      signal: 'strong',
      verdict: 'Strong Weight Memory — well-represented clinical pattern learned during pre-training.',
      candidates: [
        { tok: 'surgery', p: 0.78 },
        { tok: 'surgical', p: 0.11 },
        { tok: 'procedures', p: 0.06 },
        { tok: 'operations', p: 0.02 },
        { tok: 'abdominal', p: 0.01 },
        { tok: 'gastrointestinal', p: 0.008 },
      ],
    };
  }
  if (q.includes('new haven') || q.includes('coal-fired')) {
    return {
      prompt,
      prompt_tokens: 9,
      entropy_bits: 2.15,
      top1_prob: 0.56,
      signal: 'strong',
      verdict: 'Strong Weight Memory — regional association learned from pre-training text.',
      candidates: [
        { tok: 'pizza', p: 0.56 },
        { tok: 'apizza', p: 0.24 },
        { tok: 'thin-crust', p: 0.07 },
        { tok: 'brick', p: 0.04 },
        { tok: 'clam', p: 0.03 },
        { tok: 'pies', p: 0.02 },
      ],
    };
  }
  return {
    prompt,
    prompt_tokens: countTokens(prompt),
    entropy_bits: 6.45,
    top1_prob: 0.12,
    signal: 'uncertain',
    verdict:
      "Not in Weights (Hallucination Zone!) — flat spread of guesses. No 'not found' error; add a document to Context (RAG)!",
    candidates: [
      { tok: '30', p: 0.12 },
      { tok: '10', p: 0.10 },
      { tok: '5', p: 0.09 },
      { tok: '15', p: 0.07 },
      { tok: '24', p: 0.06 },
      { tok: '48', p: 0.05 },
      { tok: 'not', p: 0.04 },
      { tok: 'determined', p: 0.03 },
    ],
  };
}

/* ==================== TAB 4: REASONING (CHAIN OF THOUGHT) PRESETS ==================== */
const REASONING_PRESETS = [
  {
    id: 'parts',
    tag: 'Multi-Step Math',
    label: 'Surgical Cartridges Inventory',
    prompt:
      'A hospital starts with 3 boxes of 12 surgical cartridges. They use 5 cartridges in morning cases, open 2 more boxes of 12, and then return 7 defective cartridges. How many cartridges are left?',
    expected: '48',
    expectedRegex: /\b48\b/,
    offlineDirect: '74',
    offlineCot:
      '1. Start with 3 boxes of 12 cartridges: 3 * 12 = 36.\n2. Use 5 cartridges in morning cases: 36 - 5 = 31.\n3. Open 2 more boxes of 12: 2 * 12 = 24 → 31 + 24 = 55.\n4. Return 7 defective cartridges: 55 - 7 = 48.\n\nFinal Answer: 48',
  },
  {
    id: 'budget',
    tag: 'Discount + Shipping',
    label: 'Clinic Monitor Invoice',
    prompt:
      'A clinic buys 4 surgical monitors at $3,200 each and receives a 10% volume discount on the total, then pays $450 for shipping. What is the final invoice total in dollars?',
    expected: '$11,970',
    expectedRegex: /11,?970/,
    offlineDirect: '$14,150',
    offlineCot:
      '1. Total before discount: 4 * $3,200 = $12,800.\n2. Volume discount (10%): $12,800 * 0.10 = $1,280.\n3. Price after discount: $12,800 - $1,280 = $11,520.\n4. Add shipping: $11,520 + $450 = $11,970.\n\nFinal Answer: $11,970',
  },
  {
    id: 'yield',
    tag: 'Quality Yield',
    label: 'Sterile Packaging Batch',
    prompt:
      'A sterile packaging line makes 240 trays per hour for 3 hours. 15% are pulled for QA inspection, and 18 more fail seal testing. How many trays ship?',
    expected: '594',
    expectedRegex: /\b594\b/,
    offlineDirect: '243',
    offlineCot:
      '1. Total trays produced: 240 trays/hr * 3 hrs = 720 trays.\n2. Pulled for QA inspection (15%): 720 * 0.15 = 108 trays.\n3. Remaining after QA pull: 720 - 108 = 612 trays.\n4. Subtract seal-test failures: 612 - 18 = 594 trays.\n\nFinal Answer: 594',
  },
  {
    id: 'staffing',
    tag: 'Operations Planning',
    label: 'OR Shift Staffing',
    prompt:
      'A surgical center has 6 operating rooms. Each room needs 2 scrub nurses and 1 circulating nurse per shift, plus 3 float nurses covering the whole floor. If 4 nurses call out sick, how many nurses are working that shift?',
    expected: '17',
    expectedRegex: /\b17\b/,
    offlineDirect: '10',
    offlineCot:
      '1. Nurses per OR: 2 scrub + 1 circulating = 3 nurses.\n2. Total for 6 ORs: 6 * 3 = 18 nurses.\n3. Add 3 float nurses: 18 + 3 = 21 nurses scheduled.\n4. Subtract 4 call-outs: 21 - 4 = 17 nurses working.\n\nFinal Answer: 17',
  },
];

/* ==================== TAB 5: OFFLINE FALLBACK FOR SAMPLING DEMO ==================== */
function getOfflineSamplingLogits(prompt) {
  const q = prompt.toLowerCase();
  if (q.includes('best food')) {
    return {
      prompt,
      candidates: [
        { tok: 'in', id: 304, logit: 14.8, p: 0.26 },
        { tok: 'scene', id: 6109, logit: 14.63, p: 0.22 },
        { tok: ',', id: 11, logit: 13.62, p: 0.08 },
        { tok: '.', id: 13, logit: 12.64, p: 0.03 },
        { tok: 'and', id: 323, logit: 12.6, p: 0.03 },
        { tok: 'trucks', id: 19482, logit: 12.15, p: 0.02 },
        { tok: 'of', id: 315, logit: 11.95, p: 0.015 },
        { tok: 'around', id: 2163, logit: 11.75, p: 0.012 },
      ],
    };
  }
  if (q.includes('new haven has the best')) {
    return {
      prompt,
      candidates: [
        { tok: 'pizza', id: 18442, logit: 16.4, p: 0.64 },
        { tok: 'food', id: 3607, logit: 14.64, p: 0.11 },
        { tok: 'restaurants', id: 16921, logit: 14.19, p: 0.07 },
        { tok: 'apizza', id: 42110, logit: 13.6, p: 0.04 },
        { tok: 'Italian', id: 14820, logit: 13.2, p: 0.025 },
        { tok: 'clam', id: 31204, logit: 12.9, p: 0.02 },
      ],
    };
  }
  return {
    prompt,
    candidates: [
      { tok: 'cut', id: 3922, logit: 15.1, p: 0.34 },
      { tok: 'seal', id: 14921, logit: 14.72, p: 0.23 },
      { tok: 'close', id: 3265, logit: 14.18, p: 0.14 },
      { tok: 'divide', id: 16590, logit: 13.8, p: 0.09 },
      { tok: 'staple', id: 41890, logit: 13.4, p: 0.06 },
      { tok: 'resect', id: 52104, logit: 12.9, p: 0.04 },
    ],
  };
}

/* ==================== TAB 7: AGENTS, HARNESS, SKILLS & SWARM DATA ==================== */
const AGENT_GOALS = [
  {
    id: 'cal-ticket',
    tag: '3-Tool Chain',
    label: 'Find failed Q4 OR unit, check warranty & open ticket',
    goal: 'Check which OR unit failed Q4 optical calibration, look up its warranty status, and open a Priority-1 service ticket.',
  },
  {
    id: 'cal-sop',
    tag: 'DB + Policy',
    label: 'Audit Q4 failed unit against SOP-402 rules',
    goal: 'Find which OR unit failed Q4 calibration and check SOP-402 for required out-of-calibration actions and Class II approvers.',
  },
];

const SKILLS_LIBRARY = [
  {
    id: 'review-change-order',
    folder: '📁 review-change-order/',
    taskLabel: '“Review Change Order ECO-418”',
    tokens: 420,
    files: ['SKILL.md (4-step ECO review checklist)', 'scripts/check_tolerance.py', 'resources/SOP-402_thresholds.yaml'],
    steps: [
      '1. Verify dimensional tolerance delta against baseline (±0.05 mm → PASS).',
      '2. Confirm ISO 10993-5 biocompatibility certificate attached.',
      '3. Route Class II ECO to Quality Lead + Regulatory Affairs (5-day SLA).',
    ],
  },
  {
    id: 'fda-510k-check',
    folder: '📁 fda-510k-impact/',
    taskLabel: '“Assess if supplier swap needs a new 510(k)”',
    tokens: 510,
    files: ['SKILL.md (FDA Deciding When to Submit decision tree)', 'resources/material_change_matrix.json'],
    steps: [
      '1. Check if patient-contacting material formulation changed.',
      '2. Evaluate sterilization method equivalence & biocompatibility parity.',
      '3. Draft Letter-to-File rationale if specifications remain identical.',
    ],
  },
  {
    id: 'complaint-triage',
    folder: '📁 field-complaint-triage/',
    taskLabel: '“Triage OR optical drift complaint”',
    tokens: 390,
    files: ['SKILL.md (MDR reportability & quarantine steps)', 'scripts/lookup_lot_history.py'],
    steps: [
      '1. Redact patient identifiers and tag affected serial number OUT-OF-SERVICE.',
      '2. Cross-check Q4 calibration drift against ≤ 0.25 mm threshold.',
      '3. Escalate to Post-Market Surveillance if patient injury occurred.',
    ],
  },
  {
    id: 'exec-brief',
    folder: '📁 build-exec-readout/',
    taskLabel: '“Draft weekly Pilot Readiness summary”',
    tokens: 310,
    files: ['SKILL.md (Medtronic 3-bullet risk-first format)', 'resources/readout_template.md'],
    steps: [
      '1. Lead with red/amber schedule or quality blockers.',
      '2. Quantify milestone burn-down and owner sign-offs.',
      '3. End with explicit decision needed from leadership.',
    ],
  },
];

const SWARM_WORKERS = [
  {
    id: 'w-spec',
    name: '🔎 Subagent 1 · Hardware Spec Verifier',
    ctxTokens: 310,
    task: 'Verify Project Atlas torque & battery targets against Gen-3 test logs.',
    finding: 'PASS — Torque 4.2 N·m (±0.15 N·m) and 21.6V 95-min runtime verified across 14 drop-tested housings.',
  },
  {
    id: 'w-cal',
    name: '📊 Subagent 2 · Calibration Log Analyst',
    ctxTokens: 280,
    task: 'Scan Q4 OR optical calibration CSV for out-of-spec units.',
    finding: 'BLOCKER — Unit OR-07 failed optical drift (0.42 mm > 0.25 mm limit); OR-12 and OR-19 passed.',
  },
  {
    id: 'w-reg',
    name: '🛡 Subagent 3 · SOP-402 Compliance Auditor',
    ctxTokens: 340,
    task: 'Check open Change Orders & required approvers before Oct 15 freeze.',
    finding: 'ACTION — ECO-418 gasket supplier swap needs dual sign-off (Maria Chen + David Patel, 5-day SLA).',
  },
];

/* ==================== TAB 8: DECISION GUIDE DATA ==================== */
const GUIDE_COLUMNS = [
  {
    id: 'prompting',
    pill: '1. Start Here',
    title: 'Prompting & Skills',
    changes: 'Instructions & reusable SOP folders loaded into context on demand.',
    bestFor: 'Formatting, tone, step-by-step checklists, summarizing text you paste in.',
    freshFacts: 'Only what you include in the prompt or Skill folder.',
    effort: 'Minutes–Hours · Lowest cost',
    trap: 'Stuffing 30 manuals into one giant system prompt instead of modular Skills.',
  },
  {
    id: 'rag',
    pill: '2. Your Knowledge',
    title: 'RAG (Context Retrieval)',
    changes: 'Searches external docs and injects relevant passages into the context window.',
    bestFor: '500+ internal SOPs, specs, policies, or facts that change weekly — with citations.',
    freshFacts: 'Instant — update the document and the very next answer reflects it.',
    effort: 'Days · Low–Medium cost',
    trap: 'Thinking you need Fine-Tuning just to teach the model company documents!',
  },
  {
    id: 'finetune',
    pill: '3. Specialized Weights',
    title: 'Fine-Tuning (SFT / RL)',
    changes: 'Updates the neural network weights on thousands of curated examples.',
    bestFor: 'Teaching a compact model a strict domain style, medical coding schema, or latency-critical task.',
    freshFacts: 'Frozen at training time — terrible for rapidly changing facts or citations.',
    effort: 'Weeks + Eval Dataset · High cost',
    trap: 'Fine-tuning on raw PDFs hoping it memorizes facts without hallucinating.',
  },
  {
    id: 'agents',
    pill: '4. Take Action Safely',
    title: 'Agents + MCP + Harness',
    changes: 'Lets the LLM pick steps, query live databases/APIs via MCP, and run code inside guardrails.',
    bestFor: 'Multi-step workflows across live systems (Jira, Snowflake, LIMS, calibration DBs).',
    freshFacts: 'Real-time — queries live systems at the moment you ask.',
    effort: 'Days–Weeks · Needs Harness & Evals',
    trap: 'Giving an agent write permissions without deterministic Harness approval gates.',
  },
];

const GUIDE_SCENARIOS = [
  {
    id: 'sops',
    question: '“Answer questions from 500 internal Medtronic SOPs that update every month, with citations.”',
    recommended: ['rag'],
    headline: 'Recommended: RAG (Retrieval-Augmented Generation)',
    why: 'Your facts live in changing documents and users need verifiable section citations. Indexing SOPs and retrieving top passages into context updates instantly when a policy changes.',
    whyNot: 'Why NOT Fine-Tuning? Retraining weights every month is slow and expensive, and weights still confabulate exact section numbers instead of citing verbatim text.',
  },
  {
    id: 'live-ops',
    question: '“Check live SAP inventory, verify Q4 calibration status, and draft a service ticket.”',
    recommended: ['agents', 'rag'],
    headline: 'Recommended: Agent + MCP Tools (Wrapped in a Harness)',
    why: 'Static prompts and PDFs don’t hold live database state. An Agent uses MCP connectors to query live systems step-by-step, while the Harness enforces read-only vs. approval-gated writes.',
    whyNot: 'Why NOT plain RAG? RAG retrieves text passages; an Agent actively queries structured APIs, chains multi-step decisions, and triggers workflows.',
  },
  {
    id: 'team-sops',
    question: '“Make our AI follow our team’s exact 5-step Change Order review procedure whenever asked.”',
    recommended: ['prompting'],
    headline: 'Recommended: Prompting + Modular Skills',
    why: 'Package your checklist, examples, and helper validation scripts into a Skill folder that loads on demand — zero model retraining needed and easy for engineers to edit in Markdown.',
    whyNot: 'Why NOT Fine-Tuning? A well-written Skill folder gets 95% of the behavior in 20 minutes and can be updated in a single commit.',
  },
  {
    id: 'edge-model',
    question: '“Run a fast, tiny 1.5B local model on an edge device outputting strict medical JSON codes 10,000×/day.”',
    recommended: ['finetune'],
    headline: 'Recommended: Supervised Fine-Tuning (SFT)',
    why: 'Here you want a small, ultra-fast model to internalize a specialized output format and domain shorthand without needing a 2,000-token few-shot prompt on every single call.',
    whyNot: 'Still pair with deterministic schema validation in your Harness!',
  },
];

global.LLM_DEMO_DATA = {
  tokenize,
  countTokens,
  TRAINING_PRESETS,
  generateCustomTrainingResponse,
  SYSTEM_PRESETS,
  DOSSIER_DOCS,
  CONTEXT_PRESETS,
  OFFLINE_KNOWLEDGE_MAP,
  getOfflineKnowledgeProbe,
  REASONING_PRESETS,
  getOfflineSamplingLogits,
  AGENT_GOALS,
  SKILLS_LIBRARY,
  SWARM_WORKERS,
  GUIDE_COLUMNS,
  GUIDE_SCENARIOS,
};
})(window);
