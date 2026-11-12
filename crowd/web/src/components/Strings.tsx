"use client";

import { createContext, useContext } from "react";
import { strings, type Strings } from "@/lib/i18n";

const StringsContext = createContext<Strings>(strings("en"));

/** The page's words in the gig's language; CrowdPage provides them once. */
export const StringsProvider = StringsContext.Provider;
export const useT = (): Strings => useContext(StringsContext);
