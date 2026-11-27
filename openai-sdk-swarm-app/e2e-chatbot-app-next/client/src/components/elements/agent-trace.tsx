import { useControllableState } from '@radix-ui/react-use-controllable-state';
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from '@/components/ui/collapsible';
import { cn } from '@/lib/utils';
import {
  ChevronDownIcon,
  LayersIcon,
  CheckCircleIcon,
  Loader2Icon,
} from 'lucide-react';
import type { ComponentProps, ReactNode } from 'react';
import { createContext, memo, useContext, useEffect, useState } from 'react';

type AgentTraceContextValue = {
  isStreaming: boolean;
  isOpen: boolean;
  setIsOpen: (open: boolean) => void;
  stepCount: number;
  currentAgentName: string | null;
};

const AgentTraceContext = createContext<AgentTraceContextValue | null>(null);

const useAgentTrace = () => {
  const context = useContext(AgentTraceContext);
  if (!context) {
    throw new Error('AgentTrace components must be used within AgentTrace');
  }
  return context;
};

const AUTO_CLOSE_DELAY = 500;

type AgentTraceProps = ComponentProps<typeof Collapsible> & {
  isStreaming?: boolean;
  stepCount?: number;
  currentAgentName?: string | null;
  open?: boolean;
  defaultOpen?: boolean;
  onOpenChange?: (open: boolean) => void;
};

export const AgentTrace = memo(
  ({
    className,
    isStreaming = false,
    stepCount = 0,
    currentAgentName = null,
    open,
    defaultOpen = true,
    onOpenChange,
    children,
    ...props
  }: AgentTraceProps) => {
    const [isOpen, setIsOpen] = useControllableState({
      prop: open,
      defaultProp: defaultOpen,
      onChange: onOpenChange,
    });

    const [hasAutoClosedRef, setHasAutoClosedRef] = useState(false);

    // Auto-close when streaming ends (once only)
    useEffect(() => {
      if (defaultOpen && !isStreaming && isOpen && !hasAutoClosedRef) {
        const timer = setTimeout(() => {
          setIsOpen(false);
          setHasAutoClosedRef(true);
        }, AUTO_CLOSE_DELAY);

        return () => clearTimeout(timer);
      }
    }, [isStreaming, isOpen, defaultOpen, setIsOpen, hasAutoClosedRef]);

    const handleOpenChange = (newOpen: boolean) => {
      setIsOpen(newOpen);
    };

    // Don't render if there are no steps
    if (stepCount === 0 && !isStreaming) {
      return null;
    }

    return (
      <AgentTraceContext.Provider
        value={{
          isStreaming,
          isOpen,
          setIsOpen,
          stepCount,
          currentAgentName,
        }}
      >
        <Collapsible
          className={cn('not-prose', className)}
          onOpenChange={handleOpenChange}
          open={isOpen}
          {...props}
        >
          {children}
        </Collapsible>
      </AgentTraceContext.Provider>
    );
  },
);

type AgentTraceTriggerProps = ComponentProps<typeof CollapsibleTrigger>;

export const AgentTraceTrigger = memo(
  ({ className, children, ...props }: AgentTraceTriggerProps) => {
    const { isStreaming, isOpen, stepCount, currentAgentName } = useAgentTrace();

    return (
      <CollapsibleTrigger
        className={cn(
          'flex items-center gap-1.5 rounded-md border px-3 py-2 text-muted-foreground text-xs transition-colors hover:bg-muted/50 hover:text-foreground',
          className,
        )}
        {...props}
      >
        {children ?? (
          <>
            <LayersIcon className="size-4" />
            {isStreaming ? (
              <>
                <Loader2Icon className="size-3 animate-spin" />
                <p>
                  Working
                  {currentAgentName ? ` with ${formatAgentName(currentAgentName)}` : ''}
                  ...
                </p>
                {stepCount > 0 && (
                  <span className="text-muted-foreground/70">
                    ({stepCount} {stepCount === 1 ? 'step' : 'steps'} completed)
                  </span>
                )}
              </>
            ) : (
              <>
                <CheckCircleIcon className="size-3 text-green-500" />
                <p>
                  {stepCount} agent {stepCount === 1 ? 'step' : 'steps'}
                </p>
              </>
            )}
            <ChevronDownIcon
              className={cn(
                'ml-auto size-3 text-muted-foreground transition-transform',
                isOpen ? 'rotate-180' : 'rotate-0',
              )}
            />
          </>
        )}
      </CollapsibleTrigger>
    );
  },
);

type AgentTraceContentProps = ComponentProps<typeof CollapsibleContent> & {
  children: ReactNode;
};

export const AgentTraceContent = memo(
  ({ className, children, ...props }: AgentTraceContentProps) => (
    <CollapsibleContent
      className={cn(
        'mt-2',
        'data-[state=closed]:fade-out-0 data-[state=closed]:slide-out-to-top-2 data-[state=open]:slide-in-from-top-2 outline-hidden data-[state=closed]:animate-out data-[state=open]:animate-in',
        className,
      )}
      {...props}
    >
      <div className="flex flex-col gap-2 rounded-md border border-dashed p-3">
        {children}
      </div>
    </CollapsibleContent>
  ),
);

/**
 * Format snake_case agent name to Title Case.
 * E.g., "company_info_agent" -> "Company Info Agent"
 */
export const formatAgentName = (name: string): string => {
  return name
    .split('_')
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(' ');
};

AgentTrace.displayName = 'AgentTrace';
AgentTraceTrigger.displayName = 'AgentTraceTrigger';
AgentTraceContent.displayName = 'AgentTraceContent';
