import React from 'react';
import { motion } from 'framer-motion';
import {
  Accordion,
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
} from '@/components/ui/accordion';

const faqs = [
  {
    q: 'Is this truly undetectable on Triumph?',
    a: 'Yes. Our solver runs as a separate macOS application that captures your screen externally. It never injects code, modify memory, or touch the game process. From Triumph\'s perspective, there is nothing to detect.',
  },
  {
    q: 'What platforms does this support?',
    a: 'The solver runs natively on macOS (Intel and Apple Silicon). It streams your screen and works with Triumph, and other gambling/puzzle apps that feature Block Blast.',
  },
  {
    q: 'How does the computer vision work?',
    a: 'Our neural CV engine captures your game screen in real-time, identifies all active pieces and the board state, then calculates the mathematically optimal piece placement using advanced algorithms.',
  },
  {
    q: 'What is HWID binding?',
    a: 'Each license is bound to a specific Hardware ID (HWID) of your machine. This ensures one license per device. You can transfer your license to a new HWID through the dashboard if you change machines.',
  },
  {
    q: 'How much does it cost?',
    a: 'A single license costs $50. This grants you full access to the solver, bound to one HWID, with the ability to transfer to new hardware as needed.',
  },
  {
    q: 'Is there a refund policy?',
    a: 'Due to the nature of digital software, all sales are final. We stand behind our product — the solver works as advertised.',
  },
  {
    q: 'How often is the solver updated?',
    a: 'We continuously monitor for any changes in game structure or detection methods. Updates are deployed automatically to ensure the solver remains operational and undetectable.',
  },
];

export default function FAQ() {
  return (
    <section id="faq" className="relative py-32 overflow-hidden">
      <div className="absolute inset-0 grid-bg opacity-20" />

      <div className="relative max-w-3xl mx-auto px-6">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="text-center mb-16"
        >
          <p className="text-xs tracking-[0.3em] text-ember mb-3">// INTELLIGENCE BRIEFING</p>
          <h2 className="text-3xl md:text-4xl font-extrabold tracking-tight">
            FREQUENTLY ASKED <span className="text-signal">QUESTIONS</span>
          </h2>
        </motion.div>

        <Accordion type="single" collapsible className="space-y-2">
          {faqs.map((faq, i) => (
            <motion.div
              key={i}
              initial={{ opacity: 0, y: 10 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              transition={{ delay: i * 0.05 }}
            >
              <AccordionItem value={`faq-${i}`} className="border border-carbon bg-carbon/30 px-5">
                <AccordionTrigger className="text-sm text-left hover:text-ember transition-colors py-4 tracking-wide">
                  <span className="flex items-center gap-3">
                    <span className="text-signal text-xs font-bold">{String(i + 1).padStart(2, '0')}</span>
                    {faq.q}
                  </span>
                </AccordionTrigger>
                <AccordionContent className="text-xs text-muted-foreground leading-relaxed pb-4">
                  {faq.a}
                </AccordionContent>
              </AccordionItem>
            </motion.div>
          ))}
        </Accordion>
      </div>
    </section>
  );
}
