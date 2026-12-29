import Image from "next/image";

export default function Home() {
  return (
    <main className="simplay-home">
      <Image className="simplay-artwork" src="/simplay.png" alt="Simplay music room" fill priority sizes="100vw" />
    </main>
  );
}
