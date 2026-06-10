import React from 'react';

export function Accordion({ children, className = '', type = 'single', collapsible = false }) {
  return (
    <div className={className} data-accordion-type={type} data-accordion-collapsible={collapsible}>
      {children}
    </div>
  );
}

export function AccordionItem({ children, className = '', value }) {
  return (
    <div className={className} data-accordion-item={value}>
      {children}
    </div>
  );
}

export function AccordionTrigger({ children, className = '', ...props }) {
  return (
    <button
      type="button"
      className={`w-full text-left ${className}`}
      {...props}
      onClick={(event) => {
        const item = event.currentTarget.closest('[data-accordion-item]');
        if (!item) return;
        const content = item.querySelector('[data-accordion-content]');
        if (!content) return;
        const isHidden = content.hasAttribute('hidden');
        if (isHidden) {
          content.removeAttribute('hidden');
        } else {
          content.setAttribute('hidden', '');
        }
      }}
    >
      {children}
    </button>
  );
}

export function AccordionContent({ children, className = '' }) {
  return (
    <div className={className} data-accordion-content hidden>
      {children}
    </div>
  );
}
