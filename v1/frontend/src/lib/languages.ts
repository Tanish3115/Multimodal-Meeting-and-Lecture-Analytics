export const LANGUAGES = {
  en: 'English', kn: 'Kannada', hi: 'Hindi', ta: 'Tamil', te: 'Telugu',
  ml: 'Malayalam', fr: 'French', es: 'Spanish', de: 'German',
} as const;

export const languageOptions = Object.entries(LANGUAGES);
export const languageCodes = Object.keys(LANGUAGES) as [keyof typeof LANGUAGES, ...(keyof typeof LANGUAGES)[]];
